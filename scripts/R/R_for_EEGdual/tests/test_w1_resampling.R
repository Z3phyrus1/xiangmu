args_all <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args_all, value = TRUE)
if (length(file_arg) != 1L) {
  stop("Run this test with Rscript.")
}

test_file <- normalizePath(sub("^--file=", "", file_arg), mustWork = TRUE)
source(file.path(dirname(test_file), "..", "w1_resampling_functions.R"))

assert_true <- function(condition, message) {
  if (!isTRUE(condition)) stop(message, call. = FALSE)
}

assert_equal <- function(actual, expected, message, tolerance = 1e-10) {
  equal <- if (is.numeric(actual) && is.numeric(expected)) {
    isTRUE(all.equal(actual, expected, tolerance = tolerance, check.attributes = FALSE))
  } else {
    identical(actual, expected)
  }
  if (!equal) {
    stop(
      sprintf("%s\nActual: %s\nExpected: %s", message, paste(actual, collapse = ", "), paste(expected, collapse = ", ")),
      call. = FALSE
    )
  }
}

assert_error <- function(expression, pattern, message) {
  caught <- tryCatch(
    {
      force(expression)
      NULL
    },
    error = function(e) conditionMessage(e)
  )
  if (is.null(caught) || !grepl(pattern, caught, fixed = TRUE)) {
    stop(sprintf("%s\nCaught: %s", message, ifelse(is.null(caught), "no error", caught)), call. = FALSE)
  }
}

make_fixture <- function() {
  dual <- expand.grid(
    decision = c(1L, 2L),
    trial = seq_len(10L),
    id = c(101L, 202L),
    KEEP.OUT.ATTRS = FALSE
  )
  dual <- dual[order(dual$id, dual$trial, dual$decision), ]
  dual$session <- 1L
  dual$block <- 1L
  dual$dual <- 1L
  dual$task <- ifelse(dual$decision == 1L, "motion", "orientation")
  dual$s <- ifelse(dual$decision == 1L, dual$trial, -dual$trial)
  dual$rr <- as.integer((dual$trial + dual$decision) %% 2L)
  dual$acc <- 1L

  control <- dual[dual$id == 101L & dual$trial == 1L, ]
  control$dual <- 0L
  rbind(dual, control)
}

test_sampling_keeps_70_percent_complete_trials_per_subject <- function() {
  sampled <- sample_dual_trials(make_fixture(), keep_fraction = 0.70, seed = 17L)
  trial_counts <- table(sampled$id) / 2L
  assert_equal(as.numeric(trial_counts), c(7, 7), "Each subject must retain exactly 7 of 10 complete trials.")
  assert_true(all(sampled$dual == 1L), "Control rows must not enter a dual-trial sample.")

  pair_sizes <- table(sampled$.trial_key)
  assert_true(all(pair_sizes == 2L), "Every retained trial must contain exactly two rows.")
  task_counts <- tapply(sampled$task, sampled$.trial_key, function(x) length(unique(x)))
  assert_true(all(task_counts == 2L), "Both tasks must be retained for every selected trial.")
}

test_sampling_is_reproducible_and_seed_changes_selection <- function() {
  first <- sample_dual_trials(make_fixture(), keep_fraction = 0.70, seed = 99L)
  repeat_first <- sample_dual_trials(make_fixture(), keep_fraction = 0.70, seed = 99L)
  second <- sample_dual_trials(make_fixture(), keep_fraction = 0.70, seed = 100L)

  keys_first <- sort(unique(first$.trial_key))
  assert_equal(keys_first, sort(unique(repeat_first$.trial_key)), "The same seed must reproduce the same trials.")
  assert_true(!identical(keys_first, sort(unique(second$.trial_key))), "Different seeds should change the selected trials.")
}

test_incomplete_trial_is_rejected <- function() {
  broken <- make_fixture()
  broken <- broken[-which(broken$id == 101L & broken$trial == 3L & broken$decision == 2L & broken$dual == 1L), ]
  assert_error(
    sample_dual_trials(broken, keep_fraction = 0.70, seed = 1L),
    "exactly two rows",
    "An incomplete trial must fail before sampling."
  )
}

test_decision_rows_are_paired_by_trial_not_input_order <- function() {
  fixture <- make_fixture()
  fixture <- fixture[fixture$dual == 1L & fixture$id == 101L & fixture$trial <= 3L, ]
  shuffled <- fixture[c(6, 1, 4, 3, 2, 5), ]
  paired <- prepare_decision_data(shuffled)

  assert_equal(paired$s1, c(1, 2, 3), "Decision-1 stimuli must be ordered and paired by trial.")
  assert_equal(paired$s2, c(-1, -2, -3), "Decision-2 stimuli must match the same trials.")
  assert_equal(nrow(paired), 3L, "One model row must be produced per complete trial.")
}

test_summary_reports_subject_distribution_and_failures <- function() {
  values <- data.frame(
    iteration = rep(1:4, 2),
    id = rep(c(101L, 202L), each = 4L),
    w1 = c(1, 2, 3, 4, 10, NA, 14, 18),
    status = c(rep("ok", 5), "error", "ok", "ok"),
    stringsAsFactors = FALSE
  )
  summary <- summarise_w1(values, n_requested = 4L)
  first <- summary[summary$id == 101L, ]
  second <- summary[summary$id == 202L, ]

  assert_equal(first$n_success, 4L, "All finite successful fits must be counted.")
  assert_equal(first$mean_w1, 2.5, "Mean w1 must be calculated within subject.")
  assert_equal(first$median_w1, 2.5, "Median w1 must be calculated within subject.")
  assert_equal(second$n_success, 3L, "Failed fits must be excluded from w1 summaries.")
  assert_equal(second$n_failed, 1L, "Failed fits must remain visible in the summary.")
  assert_equal(second$mean_w1, 14, "Available successful iterations must still be summarized.")
}

test_w1_model_environment_does_not_require_full_model_packages <- function() {
  model_environment <- make_w1_model_environment()
  decision_data <- data.frame(
    s1 = c(-1.2, 0.7),
    s2 = c(0.4, -0.9),
    r1 = c(0, 1),
    r2 = c(1, 0)
  )
  likelihood <- model_environment$l_sub2_nf(c(0.8, -0.4), decision_data)

  assert_true(is.finite(likelihood), "The sub2 likelihood must run using base R only.")
  assert_true(is.function(model_environment$fit_sub_model), "The minimal environment must expose fit_sub_model.")
}

test_environment <- environment()
tests <- Filter(
  function(name) is.function(get(name, envir = test_environment)),
  ls(pattern = "^test_", envir = test_environment)
)
for (test_name in tests) {
  get(test_name, envir = test_environment)()
  cat(sprintf("PASS %s\n", test_name))
}
cat(sprintf("All %d tests passed.\n", length(tests)))
