# -*- coding: utf-8 -*-
"""
Created on Wed Aug  5 15:56:48 2026

@author: WANGLIANGFU

Group-level plotting for Task1/Task2 response-intensity regression decoding.

Expected input structure
------------------------
results_root/
    sub18/sub18_response_intensity_regression.npz
    sub19/sub19_response_intensity_regression.npz
    ...

The script automatically finds every matching NPZ recursively. You do not need
an ID list and do not need to edit one subject at a time.

Outputs
-------
1. group_t1_response_r2.png
2. group_t1_response_explained_variance.png
3. group_t2_response_r2.png
4. group_t2_response_explained_variance.png
5. response_intensity_regression_subject_metrics.csv
6. response_intensity_regression_group_timecourses.csv

The group mean and SEM are calculated across subjects using each subject's
mean cross-validation score curve. This is different from averaging the
within-subject CV-fold SEM values.
"""

from __future__ import print_function

import argparse
import glob
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


NPZ_SUFFIX = '_response_intensity_regression.npz'

REQUIRED_KEYS = (
    'times_t1',
    'times_t2',
    't1_r2_mean',
    't1_explained_variance_mean',
    't2_r2_mean',
    't2_explained_variance_mean',
)


def subject_number(subject):
    """Return the numeric portion of a subject name for natural sorting."""
    match = re.search(r'(\d+)', str(subject))
    return int(match.group(1)) if match else sys.maxsize


def subject_from_path(path):
    """Infer subject name from the NPZ filename or its parent directory."""
    base = os.path.basename(path)
    match = re.search(r'(sub\d+)', base, flags=re.IGNORECASE)
    if match:
        return match.group(1).lower()

    parent = os.path.basename(os.path.dirname(path))
    match = re.search(r'(sub\d+)', parent, flags=re.IGNORECASE)
    if match:
        return match.group(1).lower()

    raise RuntimeError('Cannot infer subject ID from: {0}'.format(path))


def discover_npz_files(results_root):
    """Recursively find and numerically sort all subject result NPZ files."""
    pattern = os.path.join(os.path.abspath(results_root), '**', '*' + NPZ_SUFFIX)
    files = glob.glob(pattern, recursive=True)
    files = [path for path in files if os.path.isfile(path)]
    files.sort(key=lambda path: (subject_number(subject_from_path(path)), path))

    if not files:
        raise RuntimeError(
            'No files matching *{0} were found under:\n{1}'.format(
                NPZ_SUFFIX,
                os.path.abspath(results_root),
            )
        )

    subjects = [subject_from_path(path) for path in files]
    duplicated = sorted(set([s for s in subjects if subjects.count(s) > 1]))
    if duplicated:
        raise RuntimeError(
            'Multiple NPZ files were found for these subjects: {0}'.format(duplicated)
        )

    return files


def _validate_time_axis(reference, current, subject, key):
    if reference.shape != current.shape or not np.allclose(
        reference, current, rtol=0.0, atol=1e-12, equal_nan=False
    ):
        raise RuntimeError(
            '{0}: {1} differs from the other subjects. '
            'All subjects must use an identical time axis.'.format(subject, key)
        )


def _group_sem(values):
    """SEM across subjects at each time point."""
    values = np.asarray(values, dtype=float)
    counts = np.sum(np.isfinite(values), axis=0)
    sem = np.full(values.shape[1], np.nan, dtype=float)
    valid = counts > 1
    if np.any(valid):
        sem[valid] = (
            np.nanstd(values[:, valid], axis=0, ddof=1) /
            np.sqrt(counts[valid].astype(float))
        )
    return sem


def load_group_results(npz_files):
    """Load subject curves, validate dimensions, and calculate group summaries."""
    subjects = []
    times_t1 = None
    times_t2 = None

    curves = {
        't1_r2': [],
        't1_explained_variance': [],
        't2_r2': [],
        't2_explained_variance': [],
    }

    for path in npz_files:
        subject = subject_from_path(path)
        with np.load(path, allow_pickle=False) as data:
            missing = [key for key in REQUIRED_KEYS if key not in data.files]
            if missing:
                raise RuntimeError(
                    '{0} is missing required NPZ keys: {1}'.format(subject, missing)
                )

            current_t1 = np.asarray(data['times_t1'], dtype=float).reshape(-1)
            current_t2 = np.asarray(data['times_t2'], dtype=float).reshape(-1)

            if times_t1 is None:
                times_t1 = current_t1
                times_t2 = current_t2
            else:
                _validate_time_axis(times_t1, current_t1, subject, 'times_t1')
                _validate_time_axis(times_t2, current_t2, subject, 'times_t2')

            current_curves = {
                't1_r2': np.asarray(data['t1_r2_mean'], dtype=float).reshape(-1),
                't1_explained_variance': np.asarray(
                    data['t1_explained_variance_mean'], dtype=float
                ).reshape(-1),
                't2_r2': np.asarray(data['t2_r2_mean'], dtype=float).reshape(-1),
                't2_explained_variance': np.asarray(
                    data['t2_explained_variance_mean'], dtype=float
                ).reshape(-1),
            }

            if current_curves['t1_r2'].shape != times_t1.shape:
                raise RuntimeError('{0}: Task1 R2 length does not match times_t1.'.format(subject))
            if current_curves['t1_explained_variance'].shape != times_t1.shape:
                raise RuntimeError(
                    '{0}: Task1 explained variance length does not match times_t1.'.format(subject)
                )
            if current_curves['t2_r2'].shape != times_t2.shape:
                raise RuntimeError('{0}: Task2 R2 length does not match times_t2.'.format(subject))
            if current_curves['t2_explained_variance'].shape != times_t2.shape:
                raise RuntimeError(
                    '{0}: Task2 explained variance length does not match times_t2.'.format(subject)
                )

            for name, curve in current_curves.items():
                curves[name].append(curve)

        subjects.append(subject)

    result = {
        'subjects': subjects,
        'times_t1': times_t1,
        'times_t2': times_t2,
    }

    for name, subject_curves in curves.items():
        matrix = np.vstack(subject_curves)
        result[name] = matrix
        result[name + '_group_mean'] = np.nanmean(matrix, axis=0)
        result[name + '_group_sem'] = _group_sem(matrix)
        result[name + '_n'] = np.sum(np.isfinite(matrix), axis=0)

    return result


def summarize_subject_curve(times, curve):
    """Calculate compact descriptive metrics for one subject curve."""
    times = np.asarray(times, dtype=float).reshape(-1)
    curve = np.asarray(curve, dtype=float).reshape(-1)

    if times.shape != curve.shape:
        raise ValueError('times and curve must have the same shape.')
    if not np.any(np.isfinite(curve)):
        raise ValueError('curve contains no finite values.')

    finite = np.isfinite(curve)
    finite_curve = curve[finite]
    finite_times = times[finite]
    peak_index = int(np.nanargmax(finite_curve))

    post_mask = finite & (times >= 0.0)
    if np.any(post_mask):
        post_curve = curve[post_mask]
        post_times = times[post_mask]
        post_index = int(np.nanargmax(post_curve))
        post_peak_score = float(post_curve[post_index])
        post_peak_time = float(post_times[post_index])
    else:
        post_peak_score = np.nan
        post_peak_time = np.nan

    return {
        'overall_mean': float(np.nanmean(finite_curve)),
        'peak_score': float(finite_curve[peak_index]),
        'peak_time_s': float(finite_times[peak_index]),
        'postresponse_peak_score': post_peak_score,
        'postresponse_peak_time_s': post_peak_time,
        'positive_fraction': float(np.mean(finite_curve > 0.0)),
        'n_timepoints': int(finite_curve.size),
    }


def create_subject_metrics_table(group):
    """Create one row per subject and metric."""
    rows = []
    definitions = (
        ('Task1', 'R2', 'times_t1', 't1_r2'),
        ('Task1', 'explained_variance', 'times_t1', 't1_explained_variance'),
        ('Task2', 'R2', 'times_t2', 't2_r2'),
        ('Task2', 'explained_variance', 'times_t2', 't2_explained_variance'),
    )

    for subject_index, subject in enumerate(group['subjects']):
        for task, metric, time_key, curve_key in definitions:
            row = {
                'subject': subject,
                'task': task,
                'metric': metric,
            }
            row.update(
                summarize_subject_curve(
                    group[time_key],
                    group[curve_key][subject_index],
                )
            )
            rows.append(row)

    return pd.DataFrame(rows)


def create_group_timecourse_table(group):
    """Create a long-format table containing all group curves."""
    frames = []
    definitions = (
        ('Task1', 'R2', 'times_t1', 't1_r2'),
        ('Task1', 'explained_variance', 'times_t1', 't1_explained_variance'),
        ('Task2', 'R2', 'times_t2', 't2_r2'),
        ('Task2', 'explained_variance', 'times_t2', 't2_explained_variance'),
    )

    for task, metric, time_key, curve_key in definitions:
        frames.append(pd.DataFrame({
            'task': task,
            'metric': metric,
            'time_s': group[time_key],
            'group_mean': group[curve_key + '_group_mean'],
            'group_sem': group[curve_key + '_group_sem'],
            'n_subjects': group[curve_key + '_n'],
        }))

    return pd.concat(frames, axis=0, ignore_index=True)


def plot_group_curve(
    times,
    subject_curves,
    group_mean,
    group_sem,
    title,
    ylabel,
    save_path,
    show_individuals=False,
    dpi=180,
):
    """Plot one standalone group curve with across-subject SEM."""
    times = np.asarray(times, dtype=float)
    subject_curves = np.asarray(subject_curves, dtype=float)
    group_mean = np.asarray(group_mean, dtype=float)
    group_sem = np.asarray(group_sem, dtype=float)

    fig, ax = plt.subplots(figsize=(10, 5.5))

    if show_individuals:
        for curve in subject_curves:
            ax.plot(times, curve, color='0.75', linewidth=0.7, alpha=0.35)

    line = ax.plot(
        times,
        group_mean,
        linewidth=2.2,
        label='Group mean (n={0})'.format(subject_curves.shape[0]),
    )[0]
    line_color = line.get_color()

    ax.fill_between(
        times,
        group_mean - group_sem,
        group_mean + group_sem,
        color=line_color,
        alpha=0.22,
        linewidth=0,
        label='±1 SEM across subjects',
    )

    ax.axhline(0.0, linestyle='--', linewidth=1.2, color=line_color)
    ax.axvline(0.0, linestyle=':', linewidth=1.2, color=line_color)
    ax.set_xlabel('Time from response onset (s)')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc='best', frameon=False)
    ax.margins(x=0.0)
    fig.tight_layout()

    fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def print_group_summary(group):
    definitions = (
        ('Task1 response R2', 'times_t1', 't1_r2_group_mean'),
        ('Task1 response explained variance', 'times_t1', 't1_explained_variance_group_mean'),
        ('Task2 response R2', 'times_t2', 't2_r2_group_mean'),
        ('Task2 response explained variance', 'times_t2', 't2_explained_variance_group_mean'),
    )

    print('\n================ GROUP SUMMARY ================')
    print('Subjects: {0}'.format(len(group['subjects'])))
    print(', '.join(group['subjects']))

    for label, time_key, curve_key in definitions:
        times = group[time_key]
        curve = group[curve_key]
        peak_index = int(np.nanargmax(curve))
        print(
            '{0}: overall mean={1:.6f}, peak={2:.6f} at {3:.3f} s'.format(
                label,
                float(np.nanmean(curve)),
                float(curve[peak_index]),
                float(times[peak_index]),
            )
        )
    print('================================================\n')


def run(results_root, output_dir, show_individuals=False, dpi=180):
    npz_files = discover_npz_files(results_root)

    print('Found {0} subject NPZ files:'.format(len(npz_files)))
    for path in npz_files:
        print('  {0}: {1}'.format(subject_from_path(path), path))

    group = load_group_results(npz_files)
    os.makedirs(output_dir, exist_ok=True)

    plots = (
        (
            group['times_t1'], group['t1_r2'],
            group['t1_r2_group_mean'], group['t1_r2_group_sem'],
            'Task1 response → abs1: R²', 'Cross-validated R²',
            'group_t1_response_r2.png',
        ),
        (
            group['times_t1'], group['t1_explained_variance'],
            group['t1_explained_variance_group_mean'],
            group['t1_explained_variance_group_sem'],
            'Task1 response → abs1: explained variance',
            'Explained variance',
            'group_t1_response_explained_variance.png',
        ),
        (
            group['times_t2'], group['t2_r2'],
            group['t2_r2_group_mean'], group['t2_r2_group_sem'],
            'Task2 response → abs2: R²', 'Cross-validated R²',
            'group_t2_response_r2.png',
        ),
        (
            group['times_t2'], group['t2_explained_variance'],
            group['t2_explained_variance_group_mean'],
            group['t2_explained_variance_group_sem'],
            'Task2 response → abs2: explained variance',
            'Explained variance',
            'group_t2_response_explained_variance.png',
        ),
    )

    for (
        times, subject_curves, group_mean, group_sem,
        title, ylabel, filename,
    ) in plots:
        save_path = os.path.join(output_dir, filename)
        plot_group_curve(
            times=times,
            subject_curves=subject_curves,
            group_mean=group_mean,
            group_sem=group_sem,
            title=title,
            ylabel=ylabel,
            save_path=save_path,
            show_individuals=show_individuals,
            dpi=dpi,
        )
        print('Saved: {0}'.format(os.path.abspath(save_path)))

    subject_table = create_subject_metrics_table(group)
    subject_csv = os.path.join(
        output_dir,
        'response_intensity_regression_subject_metrics.csv',
    )
    subject_table.to_csv(subject_csv, index=False, encoding='utf-8-sig')
    print('Saved: {0}'.format(os.path.abspath(subject_csv)))

    group_table = create_group_timecourse_table(group)
    group_csv = os.path.join(
        output_dir,
        'response_intensity_regression_group_timecourses.csv',
    )
    group_table.to_csv(group_csv, index=False, encoding='utf-8-sig')
    print('Saved: {0}'.format(os.path.abspath(group_csv)))

    print_group_summary(group)
    return group


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description=(
            'Automatically load all subject response-intensity regression NPZ '
            'files and draw Task1/Task2 response-locked group curves.'
        )
    )
    parser.add_argument(
        '--results-root',
        default=os.path.join('..', '..', '..', 'results', 'response_intensity_regression'),
        help=(
            'Root directory containing sub*/sub*_response_intensity_regression.npz. '
            'The search is recursive.'
        ),
    )
    parser.add_argument(
        '--output-dir',
        default=os.path.join('..', '..', '..', 'figures', 'response_intensity_regression_group'),
        help='Directory in which figures and CSV summaries will be saved.',
    )
    parser.add_argument(
        '--show-individuals',
        action='store_true',
        help='Also draw every subject curve as a thin gray line.',
    )
    parser.add_argument(
        '--dpi',
        type=int,
        default=180,
        help='PNG resolution. Default: 180.',
    )
    return parser


def main():
    args = build_arg_parser().parse_args()
    run(
        results_root=args.results_root,
        output_dir=args.output_dir,
        show_individuals=args.show_individuals,
        dpi=args.dpi,
    )


if __name__ == '__main__':
    main()