#!/usr/bin/env python3
"""Refit ICA separately; publish models only after existing S1/S2 epochs match."""
import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Edit these defaults, or override them with command line arguments.
subject = 'sub21'
category = 'discrete'
raw_root = None       # None -> project_root/data/eeg/<subject>, excludes nested sibling copies
audit_root = None     # None -> project_root/data/clean_EEG
settings_path = None # None -> project_root/scripts/py/1.preprocessing/common_settings.py
output_root = None   # None -> project_root/results/tfr_ica_refit_verified
n_jobs = 1


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subject', default=subject)
    parser.add_argument('--category', choices=['discrete', 'nondiscrete'], default=category)
    parser.add_argument('--project-root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--raw-root', type=Path, default=raw_root)
    parser.add_argument('--audit-root', type=Path, default=audit_root)
    parser.add_argument('--settings-path', type=Path, default=settings_path,
                        help='Original preprocessing settings file, preferably the historical job copy')
    parser.add_argument('--output-root', type=Path, default=output_root)
    parser.add_argument('--n-jobs', type=positive_int, default=n_jobs)
    parser.add_argument('--check-inputs', action='store_true',
                        help='Validate paths/settings/audits only; do not fit or save ICA')
    args = parser.parse_args(argv)

    from ica_refit import inspect_refit_inputs, refit_subject
    options = dict(project_root=args.project_root, raw_root=args.raw_root,
                   audit_root=args.audit_root, settings_path=args.settings_path)
    if args.check_inputs:
        result = inspect_refit_inputs(args.subject, args.category, **options)
    else:
        result = refit_subject(args.subject, args.category, **options,
                               output_root=args.output_root, n_jobs=args.n_jobs)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    return result


if __name__ == '__main__':
    main()
