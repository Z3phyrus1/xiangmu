#!/usr/bin/env Rscript

script_path <- function() {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) != 1L) stop("Run this file with Rscript.", call. = FALSE)
  normalizePath(sub("^--file=", "", file_arg), mustWork = TRUE)
}

parse_boolean <- function(value, name) {
  normalized <- tolower(value)
  if (normalized %in% c("true", "t", "1", "yes", "y")) return(TRUE)
  if (normalized %in% c("false", "f", "0", "no", "n")) return(FALSE)
  stop(sprintf("--%s must be true or false.", name), call. = FALSE)
}

print_help <- function(defaults) {
  cat(paste0(
    "Repeated 70% trial subsampling and w1 fitting\n\n",
    "Usage:\n",
    "  Rscript 2.fit_models_w1_1000.R [--name=value ...]\n\n",
    "Options:\n",
    "  --input=PATH             Semicolon-delimited data_nu.txt\n",
    "  --output-dir=PATH        Output folder (default: data/behavior_for_behavior/w1_1000)\n",
    "  --n-iterations=N         Number of iterations (default: ", defaults$n_iterations, ")\n",
    "  --keep-fraction=NUMBER   Fraction retained per subject (default: ", defaults$keep_fraction, ")\n",
    "  --base-seed=N            Seed for iteration 1 (default: ", defaults$base_seed, ")\n",
    "  --mode=w1|full           w1: fit sub2 only; full: reproduce all four fits\n",
    "  --workers=N              Fork workers on Linux/macOS; Windows uses 1\n",
    "  --save-samples=true|false  Save each sampled data_nu file\n",
    "  --resume=true|false      Skip completed iteration files\n",
    "  --reference-fit=PATH     Existing full-data fit_par.txt for comparison\n",
    "  --help                   Show this message\n"
  ))
}

parse_arguments <- function(project_root) {
  defaults <- list(
    input = file.path(project_root, "data", "behavior_for_behavior", "data_nu.txt"),
    output_dir = file.path(project_root, "data", "behavior_for_behavior", "w1_1000"),
    n_iterations = 1000L,
    keep_fraction = 0.70,
    base_seed = 20260819L,
    mode = "w1",
    workers = 1L,
    save_samples = FALSE,
    resume = TRUE,
    reference_fit = file.path(project_root, "data", "behavior_for_behavior", "fit_par.txt")
  )
  raw <- commandArgs(trailingOnly = TRUE)
  if ("--help" %in% raw) {
    print_help(defaults)
    quit(save = "no", status = 0L)
  }
  allowed <- c("input", "output-dir", "n-iterations", "keep-fraction", "base-seed",
               "mode", "workers", "save-samples", "resume", "reference-fit")
  for (argument in raw) {
    if (!grepl("^--[^=]+=.*$", argument)) {
      stop(sprintf("Invalid argument format: %s (expected --name=value)", argument), call. = FALSE)
    }
    pieces <- strsplit(sub("^--", "", argument), "=", fixed = TRUE)[[1L]]
    name <- pieces[1L]
    value <- paste(pieces[-1L], collapse = "=")
    if (!name %in% allowed) stop(sprintf("Unknown option: --%s", name), call. = FALSE)
    list_name <- gsub("-", "_", name, fixed = TRUE)
    defaults[[list_name]] <- value
  }

  defaults$n_iterations <- as.integer(defaults$n_iterations)
  defaults$keep_fraction <- as.numeric(defaults$keep_fraction)
  defaults$base_seed <- as.integer(defaults$base_seed)
  defaults$workers <- as.integer(defaults$workers)
  if (is.character(defaults$save_samples)) defaults$save_samples <- parse_boolean(defaults$save_samples, "save-samples")
  if (is.character(defaults$resume)) defaults$resume <- parse_boolean(defaults$resume, "resume")

  if (is.na(defaults$n_iterations) || defaults$n_iterations < 1L) stop("--n-iterations must be at least 1.", call. = FALSE)
  if (is.na(defaults$keep_fraction) || defaults$keep_fraction <= 0 || defaults$keep_fraction > 1) {
    stop("--keep-fraction must be in (0, 1].", call. = FALSE)
  }
  if (is.na(defaults$base_seed) || defaults$base_seed < 1L ||
      defaults$base_seed + defaults$n_iterations - 1 > .Machine$integer.max) {
    stop("The requested iteration seeds exceed R's integer range.", call. = FALSE)
  }
  if (is.na(defaults$workers) || defaults$workers < 1L) stop("--workers must be at least 1.", call. = FALSE)
  defaults$mode <- match.arg(defaults$mode, c("w1", "full"))
  defaults
}

load_model_environment <- function(project_root, mode) {
  packages <- if (mode == "w1") "optimx" else c("truncnorm", "optimx", "numDeriv")
  missing_packages <- packages[!vapply(packages, requireNamespace, logical(1L), quietly = TRUE)]
  if (length(missing_packages) > 0L) {
    stop(
      sprintf("Install required R packages first: install.packages(c(%s))",
              paste(sprintf("\"%s\"", missing_packages), collapse = ", ")),
      call. = FALSE
    )
  }

  if (mode == "w1") return(make_w1_model_environment())

  model_root <- file.path(project_root, "scripts", "R")
  model_file <- file.path(model_root, "R", "code_all_models.R")
  if (!file.exists(model_file)) stop(sprintf("Model code not found: %s", model_file), call. = FALSE)
  old_directory <- getwd()
  on.exit(setwd(old_directory), add = TRUE)
  setwd(model_root)
  environment <- new.env(parent = globalenv())
  sys.source(model_file, envir = environment)
  environment
}

iteration_path <- function(output_dir, iteration, mode) {
  filename <- if (mode == "w1") {
    sprintf("w1_%06d.tsv", iteration)
  } else {
    sprintf("fit_par_%06d.txt", iteration)
  }
  file.path(output_dir, "iterations", filename)
}

completed_iterations <- function(output_dir, mode) {
  directory <- file.path(output_dir, "iterations")
  if (!dir.exists(directory)) return(integer())
  prefix <- if (mode == "w1") "w1" else "fit_par"
  files <- list.files(directory, pattern = sprintf("^%s_[0-9]{6}\\.(tsv|txt)$", prefix))
  as.integer(sub(sprintf("^%s_([0-9]{6})\\.(tsv|txt)$", prefix), "\\1", files))
}

write_or_validate_config <- function(options) {
  dir.create(options$output_dir, recursive = TRUE, showWarnings = FALSE)
  config_path <- file.path(options$output_dir, "run_config.tsv")
  input_path <- normalizePath(options$input, mustWork = TRUE)
  core <- c(
    input = input_path,
    input_md5 = unname(tools::md5sum(input_path)),
    keep_fraction = format(options$keep_fraction, digits = 16),
    base_seed = as.character(options$base_seed),
    mode = options$mode,
    save_samples = as.character(options$save_samples)
  )

  if (!file.exists(config_path)) {
    existing_iterations <- list.files(file.path(options$output_dir, "iterations"),
                                      pattern = "^(w1|fit_par)_[0-9]{6}\\.(tsv|txt)$")
    if (length(existing_iterations) > 0L) {
      stop("Iteration files exist without run_config.tsv. Use a different --output-dir.", call. = FALSE)
    }
  } else {
    old <- utils::read.delim(config_path, stringsAsFactors = FALSE, check.names = FALSE)
    old_core <- setNames(old$value[match(names(core), old$key)], names(core))
    mismatched <- names(core)[is.na(old_core) | old_core != core]
    if (length(mismatched) > 0L) {
      stop(
        sprintf("Existing output has incompatible configuration (%s). Use a different --output-dir.",
                paste(mismatched, collapse = ", ")),
        call. = FALSE
      )
    }
  }
  config <- data.frame(
    key = c(names(core), "last_requested_iterations", "last_requested_workers"),
    value = c(unname(core), options$n_iterations, options$workers),
    stringsAsFactors = FALSE
  )
  utils::write.table(config, config_path, row.names = FALSE, sep = "\t", quote = FALSE)
  invisible(config_path)
}

write_replace <- function(x, path, sep = "\t") {
  temporary <- sprintf("%s.tmp-%s", path, Sys.getpid())
  on.exit(if (file.exists(temporary)) unlink(temporary), add = TRUE)
  utils::write.table(x, temporary, row.names = FALSE, sep = sep, quote = FALSE, na = "NA")
  if (!file.copy(temporary, path, overwrite = TRUE)) stop(sprintf("Could not write %s", path), call. = FALSE)
  invisible(path)
}

run_iteration <- function(iteration, behavior, model_environment, options) {
  seed <- options$base_seed + iteration - 1L
  sampled <- sample_dual_trials(behavior, keep_fraction = options$keep_fraction, seed = seed)
  signature <- sample_signature(sampled)

  if (options$save_samples) {
    sample_output <- sampled[, setdiff(names(sampled), c(".source_row", ".trial_key")), drop = FALSE]
    sample_path <- file.path(options$output_dir, "samples", sprintf("data_nu_%06d.txt", iteration))
    if (!file.exists(sample_path)) {
      write_table_atomic(sample_output, sample_path, sep = ";", quote = FALSE)
    }
  }

  fit <- fit_sample(sampled, model_environment, mode = options$mode)
  metadata <- data.frame(
    iteration = rep(iteration, nrow(fit)),
    seed = rep(seed, nrow(fit)),
    sample_signature = rep(signature, nrow(fit)),
    stringsAsFactors = FALSE
  )
  fit <- cbind(metadata, fit)
  output_path <- iteration_path(options$output_dir, iteration, options$mode)
  write_table_atomic(fit, output_path, sep = "\t", quote = FALSE)
  cat(sprintf("Iteration %d/%d complete (seed=%d, sample=%s)\n",
              iteration, options$n_iterations, seed, signature))
  iteration
}

collect_results <- function(options) {
  paths <- vapply(seq_len(options$n_iterations), function(iteration) {
    iteration_path(options$output_dir, iteration, options$mode)
  }, character(1L))
  missing <- paths[!file.exists(paths)]
  if (length(missing) > 0L) stop(sprintf("Missing %d iteration output files.", length(missing)), call. = FALSE)
  all_results <- do.call(rbind, lapply(paths, utils::read.delim, stringsAsFactors = FALSE, check.names = FALSE))
  keep <- all_results$status != "ok" | (!is.na(all_results$model) & all_results$model == "sub2")
  w1_results <- all_results[keep, c("iteration", "seed", "sample_signature", "id", "w1",
                                    "theta2", "logLik", "n_trials", "status", "error"), drop = FALSE]
  w1_results <- w1_results[order(w1_results$id, w1_results$iteration), , drop = FALSE]
  rownames(w1_results) <- NULL
  w1_results
}

main <- function() {
  current_script <- script_path()
  script_directory <- dirname(current_script)
  project_root <- normalizePath(file.path(script_directory, "..", "..", ".."), mustWork = TRUE)
  source(file.path(script_directory, "w1_resampling_functions.R"))
  options <- parse_arguments(project_root)
  if (!file.exists(options$input)) stop(sprintf("Input file not found: %s", options$input), call. = FALSE)
  write_or_validate_config(options)

  behavior <- utils::read.table(
    options$input,
    header = TRUE,
    sep = ";",
    stringsAsFactors = FALSE,
    check.names = FALSE,
    comment.char = "",
    quote = ""
  )
  validate_behavior_data(behavior)
  model_environment <- load_model_environment(project_root, options$mode)

  done <- completed_iterations(options$output_dir, options$mode)
  requested <- seq_len(options$n_iterations)
  pending <- if (options$resume) setdiff(requested, done) else requested
  if (!options$resume && any(requested %in% done)) {
    stop("Iteration output already exists and --resume=false. Use a new --output-dir.", call. = FALSE)
  }

  if (length(pending) > 0L) {
    if (.Platform$OS.type == "windows" && options$workers > 1L) {
      warning("Forked parallelism is unavailable on Windows; using --workers=1.")
      options$workers <- 1L
    }
    worker <- function(iteration) run_iteration(iteration, behavior, model_environment, options)
    if (options$workers > 1L) {
      results <- parallel::mclapply(pending, worker, mc.cores = options$workers, mc.preschedule = FALSE)
      failed_workers <- vapply(results, inherits, logical(1L), what = "try-error")
      if (any(failed_workers)) stop("At least one parallel iteration failed; rerun with --resume=true after correcting the error.", call. = FALSE)
    } else {
      invisible(lapply(pending, worker))
    }
  } else {
    cat("All requested iterations already exist; rebuilding aggregate outputs.\n")
  }

  w1_results <- collect_results(options)
  summary <- summarise_w1(w1_results, n_requested = options$n_iterations)
  summary <- add_reference_w1(summary, options$reference_fit)
  write_replace(w1_results, file.path(options$output_dir, "w1_all_iterations.tsv"))
  write_replace(summary, file.path(options$output_dir, "w1_summary.tsv"))
  plot_w1_distributions(w1_results, summary, file.path(options$output_dir, "w1_distributions.pdf"))

  failures <- sum(w1_results$status != "ok")
  cat(sprintf("Finished: %d iterations, %d subjects, %d failed subject-fits.\n",
              options$n_iterations, length(unique(w1_results$id)), failures))
  cat(sprintf("Summary: %s\n", file.path(options$output_dir, "w1_summary.tsv")))
}

if (sys.nframe() == 0L) main()
