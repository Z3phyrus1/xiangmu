"""Shared generalization command-line helpers.

Current numbered functional entries call cross_main for cross-lock analysis.
main retains the historical same-lock implementation for old callers.
"""
import argparse

import common_settings as CS
import temporal_inputs
import temporal_generalization

sub = "sub18"
families = None
n_jobs = 1


def main(argv=None, *, subject=None, default_families=None, allowed_families=None, jobs=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", default=sub if subject is None else subject)
    parser.add_argument("--families", nargs="+", choices=allowed_families or temporal_inputs.FAMILIES,
                        default=families if default_families is None else list(default_families))
    parser.add_argument("--conditions", nargs="+", help="Exact condition keys from --list-conditions")
    parser.add_argument("--n-splits", type=int, default=CS.DEFAULT_N_SPLITS)
    parser.add_argument("--test-size", type=float, default=CS.DEFAULT_TEST_SIZE)
    parser.add_argument("--random-state", type=int, default=CS.DEFAULT_RANDOM_STATE)
    parser.add_argument("--n-jobs", type=int, default=n_jobs if jobs is None else jobs)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--list-conditions", action="store_true")
    args = parser.parse_args(argv)
    if args.list_conditions:
        for spec in temporal_inputs.condition_catalog(args.families):
            print("{family}\t{condition}\t{scoring}\t{label_definition}".format(**spec))
        return 0
    result = temporal_generalization.run_subject(
        args.subject, families=args.families, conditions=args.conditions,
        n_splits=args.n_splits, test_size=args.test_size, random_state=args.random_state,
        n_jobs=args.n_jobs, overwrite=args.overwrite)
    return int(result["error"] > 0)


def cross_main(argv=None, *, subject='sub18', default_families=None, allowed_families=None, jobs=1):
    from pathlib import Path
    import cross_generalization_inputs as inputs
    import cross_generalization as decoding

    allowed = tuple(inputs.FAMILIES if allowed_families is None else allowed_families)
    defaults = ['standard'] if default_families is None else list(default_families)
    parser = argparse.ArgumentParser(description=(
        'Cross-lock generalization only: S1 -> R1, S1 -> S2, R1 -> S2. '
        'Train/test the same target on disjoint trials; two time axes belong to different locks.'))
    parser.add_argument('--subject', default=subject)
    parser.add_argument('--families', nargs='+', choices=allowed, default=defaults)
    parser.add_argument('--conditions', nargs='+', help='Exact cross-lock names from --list-conditions.')
    parser.add_argument('--train-lock', nargs='+', choices=('s1','r1','s2'))
    parser.add_argument('--test-lock', nargs='+', choices=('s1','r1','s2'))
    parser.add_argument('--decode-types','--gen-decode-types', dest='targets', nargs='+',
                        help='Optional target filter; regression and conditioned families retain their defined target exceptions.')
    parser.add_argument('--n-splits', type=int, default=CS.DEFAULT_N_SPLITS)
    parser.add_argument('--test-size', type=float, default=CS.DEFAULT_TEST_SIZE)
    parser.add_argument('--random-state', type=int, default=CS.DEFAULT_RANDOM_STATE)
    parser.add_argument('--n-jobs', type=int, default=jobs)
    parser.add_argument('--result-root', type=Path)
    parser.add_argument('--figure-root', type=Path)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--list-conditions', action='store_true')
    args=parser.parse_args(argv)
    specs=inputs.condition_catalog(args.families, train_locks=args.train_lock,
                                  test_locks=args.test_lock, targets=args.targets)
    if args.conditions:
        unknown=set(args.conditions)-{spec['condition'] for spec in specs}
        if unknown:
            raise ValueError('Unknown requested cross-lock conditions: ' + ', '.join(sorted(unknown)))
        specs=[spec for spec in specs if spec['condition'] in args.conditions]
    if args.list_conditions:
        for spec in specs:
            print('{family}\t{condition}\t{scoring}\t{train_lock}\t{test_lock}\t{target}\t{label_definition}'.format(**spec))
        return 0
    result=decoding.run_subject(args.subject, families=args.families,
        conditions=[spec['condition'] for spec in specs], result_root=args.result_root,
        figure_root=args.figure_root, n_splits=args.n_splits, test_size=args.test_size,
        random_state=args.random_state, n_jobs=args.n_jobs, overwrite=args.overwrite,
        train_locks=args.train_lock,test_locks=args.test_lock,targets=args.targets)
    return int(result['error'] > 0)
