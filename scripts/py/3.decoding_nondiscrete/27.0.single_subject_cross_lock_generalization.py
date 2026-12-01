"""All-session cross-lock generalization; directions and targets match the original workflow."""
import argparse
import importlib.util
from pathlib import Path

import common_settings as CS
import generalization
from analysis_layout import SOURCE_FILES

sub = "sub18"
n_jobs = 1
analysis_mode = "generalization"
decode_method = "generalization"
gen_train_locks = ("s1", "r1", "s2")
gen_test_locks = ("s1", "r1", "s2")
gen_decode_types = ("acc1", "acc2", "w1")


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", default=sub)
    parser.add_argument("--analysis", choices=("generalization",), default=analysis_mode)
    parser.add_argument("--n-jobs", type=int, default=n_jobs)
    parser.add_argument("--legacy-generalization", action="store_true")
    generalization.add_selection_arguments(parser, gen_train_locks, gen_test_locks, gen_decode_types)
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    if args.n_jobs < 1:
        raise ValueError("n_jobs must be positive")
    if args.legacy_generalization:
        path = Path(__file__).resolve().parent / SOURCE_FILES["standard"]
        spec = importlib.util.spec_from_file_location("historical_decoding_helpers", path)
        source = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(source)
        source.n_jobs = args.n_jobs
        source.run_generalization(source.load_generalization_subject(args.subject))
    else:
        generalization.run_selection(args.subject, args.train_lock, args.test_lock, args.gen_decode_types,
            Path(CS.RESULTS_ROOT) / "cross_task_generalization_nondiscrete",
            Path(CS.FIGURES_ROOT) / "cross_task_generalization_nondiscrete",
            n_splits=CS.DEFAULT_N_SPLITS, test_size=CS.DEFAULT_TEST_SIZE,
            random_state=CS.DEFAULT_RANDOM_STATE, n_jobs=args.n_jobs, estimator_kind="nested_l1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
