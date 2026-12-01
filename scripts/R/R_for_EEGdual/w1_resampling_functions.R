# Utilities for trial-wise subsampling and repeated model fitting.
# This file is safe to source: it defines functions but does not start a run.

required_behavior_columns <- function() {
  c("id", "session", "block", "trial", "dual", "decision", "task", "s", "rr", "acc")
}

trial_key_columns <- function() {
  c("id", "session", "block", "trial")
}

make_trial_key <- function(d) {
  key_columns <- trial_key_columns()
  missing_columns <- setdiff(key_columns, names(d))
  if (length(missing_columns) > 0L) {
    stop(sprintf("Missing trial-key columns: %s", paste(missing_columns, collapse = ", ")), call. = FALSE)
  }
  if (anyNA(d[, key_columns, drop = FALSE])) {
    stop("Trial-key columns cannot contain NA values.", call. = FALSE)
  }
  do.call(paste, c(unname(d[, key_columns, drop = FALSE]), sep = "|"))
}

validate_behavior_data <- function(d) {
  missing_columns <- setdiff(required_behavior_columns(), names(d))
  if (length(missing_columns) > 0L) {
    stop(sprintf("Input data is missing columns: %s", paste(missing_columns, collapse = ", ")), call. = FALSE)
  }
  if (nrow(d) == 0L) stop("Input data has no rows.", call. = FALSE)
  invisible(TRUE)
}

validate_dual_trial_structure <- function(dual_data) {
  if (nrow(dual_data) == 0L) stop("No rows with dual == 1 were found.", call. = FALSE)
  keys <- if (".trial_key" %in% names(dual_data)) dual_data$.trial_key else make_trial_key(dual_data)

  row_counts <- table(keys)
  if (any(row_counts != 2L)) {
    example <- names(row_counts)[which(row_counts != 2L)[1L]]
    stop(sprintf("Every dual trial must contain exactly two rows; invalid trial: %s", example), call. = FALSE)
  }

  decisions_ok <- tapply(as.character(dual_data$decision), keys, function(x) setequal(x, c("1", "2")))
  if (!all(decisions_ok)) {
    example <- names(decisions_ok)[which(!decisions_ok)[1L]]
    stop(sprintf("Every dual trial must contain decisions 1 and 2; invalid trial: %s", example), call. = FALSE)
  }

  tasks_ok <- tapply(as.character(dual_data$task), keys, function(x) length(unique(x)) == 2L)
  if (!all(tasks_ok)) {
    example <- names(tasks_ok)[which(!tasks_ok)[1L]]
    stop(sprintf("Every dual trial must contain both tasks; invalid trial: %s", example), call. = FALSE)
  }
  invisible(TRUE)
}

sample_dual_trials <- function(d, keep_fraction = 0.70, seed) {
  validate_behavior_data(d)
  if (!is.numeric(keep_fraction) || length(keep_fraction) != 1L ||
      is.na(keep_fraction) || keep_fraction <= 0 || keep_fraction > 1) {
    stop("keep_fraction must be a single number in (0, 1].", call. = FALSE)
  }
  if (missing(seed) || length(seed) != 1L || is.na(seed)) {
    stop("A non-missing scalar seed is required.", call. = FALSE)
  }

  source_rows <- seq_len(nrow(d))
  dual_index <- as.character(d$dual) == "1"
  dual_data <- d[dual_index, , drop = FALSE]
  dual_data$.source_row <- source_rows[dual_index]
  dual_data$.trial_key <- make_trial_key(dual_data)
  validate_dual_trial_structure(dual_data)

  trial_index <- unique(dual_data[, c("id", ".trial_key"), drop = FALSE])
  keys_by_subject <- split(trial_index$.trial_key, as.character(trial_index$id), drop = TRUE)
  set.seed(as.integer(seed))
  selected_keys <- unlist(lapply(keys_by_subject, function(keys) {
    n_keep <- floor(length(keys) * keep_fraction + 1e-12)
    if (n_keep < 1L) {
      stop("keep_fraction retains zero trials for at least one subject.", call. = FALSE)
    }
    sample(keys, size = n_keep, replace = FALSE)
  }), use.names = FALSE)

  sampled <- dual_data[dual_data$.trial_key %in% selected_keys, , drop = FALSE]
  sampled <- sampled[order(sampled$.source_row), , drop = FALSE]
  rownames(sampled) <- NULL
  validate_dual_trial_structure(sampled)
  sampled
}

prepare_decision_data <- function(d) {
  validate_behavior_data(d)
  d$.trial_key <- make_trial_key(d)
  validate_dual_trial_structure(d)

  ordering <- do.call(order, unname(d[, c(trial_key_columns(), "decision"), drop = FALSE]))
  ordered <- d[ordering, , drop = FALSE]
  first <- ordered[as.character(ordered$decision) == "1", c(".trial_key", "s", "rr"), drop = FALSE]
  second <- ordered[as.character(ordered$decision) == "2", c(".trial_key", "s", "rr"), drop = FALSE]
  second_match <- match(first$.trial_key, second$.trial_key)
  if (anyNA(second_match)) stop("Decision rows could not be paired by trial.", call. = FALSE)

  data.frame(
    s1 = as.numeric(first$s),
    s2 = as.numeric(second$s[second_match]),
    r1 = as.numeric(first$rr),
    r2 = as.numeric(second$rr[second_match])
  )
}

sample_signature <- function(sampled) {
  keys <- sort(unique(sampled$.trial_key))
  values <- utf8ToInt(paste(keys, collapse = "\n"))
  hash <- 0
  for (value in values) hash <- (hash * 131 + value) %% 2147483647
  sprintf("%08x", as.integer(hash))
}

sanitize_error <- function(message) {
  gsub("[\r\n\t]+", " ", as.character(message))
}

make_w1_model_environment <- function() {
  model_environment <- new.env(parent = globalenv())
  evalq({
    erf <- function(x) 2 * stats::pnorm(x * sqrt(2)) - 1

    psub2_r2 <- function(obs, par) {
      transformed_r1 <- obs$r1 * 2 - 1
      confidence_probability <-
        (1 / (2 * (1 - obs$r1 + transformed_r1 * stats::pnorm(obs$s1 / par[1])))) *
        (1 - erf((par[2] - transformed_r1 * obs$s1) / (sqrt(2) * par[1])))
      transformed_r2 <- obs$r2 * 2 - 1
      confidence_probability *
        (1 - obs$r2 + transformed_r2 * stats::pnorm((obs$s2 - par[3]) / par[1])) +
        (1 - confidence_probability) *
        (1 - obs$r2 + transformed_r2 * stats::pnorm(obs$s2 / par[1]))
    }

    l_sub2_nf <- function(par, d) {
      -sum(log(psub2_r2(d, c(1, par))))
    }

    fit_sub_model <- function(d, nlevels = 2, hess = FALSE, maxb = 15) {
      if (nlevels != 2) stop("The minimal w1 environment only supports nlevels=2.", call. = FALSE)
      likelihood <- function(par, d) l_sub2_nf(par, d)
      fit <- optimx::optimx(
        par = c(1, -1),
        fn = likelihood,
        d = d,
        method = "bobyqa",
        lower = c(0, -maxb),
        upper = c(maxb, 0),
        control = list(maxfun = 100000000)
      )
      output <- list(
        par = unlist(matrix(fit[1L, 1:2], 1L, 2L)),
        value = fit$value
      )
      if (hess) {
        if (!requireNamespace("numDeriv", quietly = TRUE)) {
          stop("numDeriv is required when hess=TRUE.", call. = FALSE)
        }
        output$hessian <- numDeriv::hessian(likelihood, x = output$par, d = d)
      }
      output
    }
  }, envir = model_environment)
  model_environment
}

fit_subject_w1 <- function(subject_data, model_environment) {
  decision_data <- prepare_decision_data(subject_data)
  fit <- model_environment$fit_sub_model(
    decision_data,
    nlevels = 2,
    hess = FALSE,
    maxb = 10
  )
  data.frame(
    model = "sub2",
    logLik = -as.numeric(fit$value)[1L],
    w1 = as.numeric(fit$par)[1L],
    theta2 = as.numeric(fit$par)[2L],
    n_trials = nrow(decision_data),
    status = "ok",
    error = "",
    stringsAsFactors = FALSE
  )
}

fit_subject_all_models <- function(subject_data, model_environment) {
  decision_data <- prepare_decision_data(subject_data)
  fit_control <- list(maxit = 100000000)
  log_lik_optimal <- model_environment$l_bayes_nf(decision_data)
  sub1 <- stats::optim(
    par = -0.5,
    fn = model_environment$l_sub1_nf,
    d = decision_data,
    hessian = TRUE,
    method = "Brent",
    lower = -10,
    upper = 0,
    control = fit_control
  )
  sub2 <- model_environment$fit_sub_model(decision_data, nlevels = 2, hess = TRUE, maxb = 10)
  meta_fit <- optimx::optimx(
    par = 1,
    fn = model_environment$l_bayes_metanoise,
    d = decision_data,
    method = "bobyqa",
    lower = 0.1,
    upper = 10,
    control = list(maxfun = 10000000)
  )

  model <- c("bayes", "sub1", "sub2", "metanoise")
  log_lik <- -c(log_lik_optimal, sub1$value, sub2$value, meta_fit$value)
  n_par <- c(0L, 1L, 2L, 1L)
  aic <- 2 * n_par - 2 * log_lik
  relative_likelihood <- exp(-(aic - min(aic)) / 2)
  model_weight <- relative_likelihood / sum(relative_likelihood)

  n_per_decision <- nrow(subject_data) / 2
  mean_acc1 <- mean(subject_data$acc[as.character(subject_data$decision) == "1"])
  mean_acc2 <- mean(subject_data$acc[as.character(subject_data$decision) == "2"])
  accuracy_table <- matrix(
    c(mean_acc1 * n_per_decision, mean_acc2 * n_per_decision,
      n_per_decision - mean_acc1 * n_per_decision, n_per_decision - mean_acc2 * n_per_decision),
    2, 2,
    dimnames = list(c("d1", "d2"), c(1, 0))
  )
  accuracy_test <- stats::prop.test(accuracy_table, alternative = "less", correct = FALSE)

  data.frame(
    model = model,
    logLik = log_lik,
    n_par = n_par,
    AIC = aic,
    relModLik = relative_likelihood,
    fixed_shift = c(NA, sub1$par, NA, NA),
    w1 = c(NA, NA, sub2$par[1L], NA),
    theta2 = c(NA, NA, sub2$par[2L], NA),
    m = c(NA, NA, NA, unlist(meta_fit[1L, 1L])),
    w = model_weight,
    acc.stat = as.numeric(accuracy_test$statistic),
    acc.p.value = accuracy_test$p.value,
    n_trials = nrow(decision_data),
    status = "ok",
    error = "",
    stringsAsFactors = FALSE
  )
}

fit_sample <- function(sampled, model_environment, mode = c("w1", "full")) {
  mode <- match.arg(mode)
  subjects <- unique(sampled$id)
  results <- lapply(subjects, function(subject) {
    subject_data <- sampled[sampled$id == subject, , drop = FALSE]
    tryCatch(
      {
        fitted <- if (mode == "w1") {
          fit_subject_w1(subject_data, model_environment)
        } else {
          fit_subject_all_models(subject_data, model_environment)
        }
        fitted$id <- subject
        fitted
      },
      error = function(e) {
        base <- data.frame(
          model = if (mode == "w1") "sub2" else NA_character_,
          logLik = NA_real_,
          w1 = NA_real_,
          theta2 = NA_real_,
          n_trials = length(unique(subject_data$.trial_key)),
          status = "error",
          error = sanitize_error(conditionMessage(e)),
          id = subject,
          stringsAsFactors = FALSE
        )
        if (mode == "full") {
          base$n_par <- NA_integer_
          base$AIC <- NA_real_
          base$relModLik <- NA_real_
          base$fixed_shift <- NA_real_
          base$m <- NA_real_
          base$w <- NA_real_
          base$acc.stat <- NA_real_
          base$acc.p.value <- NA_real_
          base <- base[, c("model", "logLik", "n_par", "AIC", "relModLik", "fixed_shift",
                           "w1", "theta2", "m", "w", "acc.stat", "acc.p.value",
                           "n_trials", "status", "error", "id")]
        }
        base
      }
    )
  })
  do.call(rbind, results)
}

summarise_w1 <- function(w1_results, n_requested) {
  required <- c("iteration", "id", "w1", "status")
  missing_columns <- setdiff(required, names(w1_results))
  if (length(missing_columns) > 0L) {
    stop(sprintf("w1 results are missing columns: %s", paste(missing_columns, collapse = ", ")), call. = FALSE)
  }
  subjects <- unique(w1_results$id)
  summaries <- lapply(subjects, function(subject) {
    subject_rows <- w1_results[w1_results$id == subject, , drop = FALSE]
    valid <- subject_rows$status == "ok" & is.finite(subject_rows$w1)
    values <- subject_rows$w1[valid]
    q <- if (length(values) > 0L) {
      stats::quantile(values, probs = c(0.025, 0.25, 0.75, 0.975), names = FALSE, type = 7)
    } else {
      rep(NA_real_, 4L)
    }
    data.frame(
      id = subject,
      n_requested = as.integer(n_requested),
      n_success = length(values),
      n_failed = as.integer(n_requested) - length(values),
      mean_w1 = if (length(values) > 0L) mean(values) else NA_real_,
      sd_w1 = if (length(values) > 1L) stats::sd(values) else NA_real_,
      median_w1 = if (length(values) > 0L) stats::median(values) else NA_real_,
      q2.5_w1 = q[1L],
      q25_w1 = q[2L],
      q75_w1 = q[3L],
      q97.5_w1 = q[4L],
      min_w1 = if (length(values) > 0L) min(values) else NA_real_,
      max_w1 = if (length(values) > 0L) max(values) else NA_real_,
      stringsAsFactors = FALSE
    )
  })
  summary <- do.call(rbind, summaries)
  summary[order(summary$id), , drop = FALSE]
}

add_reference_w1 <- function(summary, reference_fit_file) {
  summary$full_data_w1 <- NA_real_
  summary$mean_minus_full <- NA_real_
  summary$full_inside_95pct <- NA
  if (is.null(reference_fit_file) || !file.exists(reference_fit_file)) return(summary)

  reference <- utils::read.table(reference_fit_file, header = TRUE, stringsAsFactors = FALSE)
  needed <- c("model", "id", "w1")
  if (!all(needed %in% names(reference))) {
    warning("Reference fit file lacks model, id, or w1; baseline comparison was skipped.")
    return(summary)
  }
  reference <- reference[reference$model == "sub2" & is.finite(reference$w1), c("id", "w1"), drop = FALSE]
  matched <- match(as.character(summary$id), as.character(reference$id))
  summary$full_data_w1 <- reference$w1[matched]
  summary$mean_minus_full <- summary$mean_w1 - summary$full_data_w1
  summary$full_inside_95pct <- with(summary, full_data_w1 >= q2.5_w1 & full_data_w1 <= q97.5_w1)
  summary
}

write_table_atomic <- function(x, path, sep = "\t", quote = FALSE) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  temporary <- sprintf("%s.tmp-%s", path, Sys.getpid())
  on.exit(if (file.exists(temporary)) unlink(temporary), add = TRUE)
  utils::write.table(x, temporary, row.names = FALSE, sep = sep, quote = quote, na = "NA")
  if (file.exists(path)) stop(sprintf("Refusing to overwrite existing iteration file: %s", path), call. = FALSE)
  if (!file.rename(temporary, path)) stop(sprintf("Could not finalize output file: %s", path), call. = FALSE)
  invisible(path)
}

plot_w1_distributions <- function(w1_results, summary, output_file) {
  successful <- w1_results[w1_results$status == "ok" & is.finite(w1_results$w1), , drop = FALSE]
  if (nrow(successful) == 0L) return(invisible(FALSE))
  grDevices::pdf(output_file, width = 12, height = 9)
  on.exit(grDevices::dev.off(), add = TRUE)
  old_parameters <- graphics::par(mfrow = c(4, 5), mar = c(3.2, 3.2, 2.3, 0.8), oma = c(1, 1, 2, 0))
  on.exit(graphics::par(old_parameters), add = TRUE)
  for (subject in unique(summary$id)) {
    values <- successful$w1[successful$id == subject]
    if (length(values) == 0L) {
      graphics::plot.new()
      graphics::title(main = sprintf("ID %s: no successful fits", subject))
      next
    }
    graphics::hist(values, breaks = "FD", main = sprintf("ID %s", subject), xlab = "w1", col = "grey85", border = "white")
    summary_row <- summary[summary$id == subject, , drop = FALSE]
    graphics::abline(v = summary_row$mean_w1, col = "#2166AC", lwd = 2)
    if ("full_data_w1" %in% names(summary_row) && is.finite(summary_row$full_data_w1)) {
      graphics::abline(v = summary_row$full_data_w1, col = "#B2182B", lwd = 2, lty = 2)
    }
  }
  graphics::mtext("w1 resampling distributions (blue = mean; red dashed = full-data fit)", outer = TRUE, cex = 1.1)
  invisible(TRUE)
}
