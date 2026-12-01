# -*- coding: utf-8 -*-
"""
Created on Wed Aug  5 15:29:23 2026

@author: WANGLIANGFU

Batch time-resolved EEG regression of trial-wise intensity using response-locked epochs.

Analyses
--------
1. Task1 response-locked EEG -> behavior column ``abs1``
2. Task2 response-locked EEG -> behavior column ``abs2``

Primary score: cross-validated R2.
Auxiliary score: cross-validated explained variance.
Both metrics use 0 as the reference baseline.

The script preserves behavior ``id_sess`` order, maps each behavior session to
exactly one EEG ``sessX`` file, and stops a subject if EEG/behavior trial counts
do not match. It never silently truncates arrays.
"""
import argparse
import importlib.util
import os
import re
import traceback
from glob import glob
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from mne.decoding import SlidingEstimator
from sklearn.linear_model import Ridge
from sklearn.metrics import explained_variance_score, r2_score
from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def get_subject_dirs(clean_eeg_root):
    """Return all ``sub*`` directories sorted by their numeric subject ID."""
    subject_dirs = [path for path in glob(os.path.join(str(clean_eeg_root), 'sub*')) if os.path.isdir(path)]

    def subject_number(path):
        match = re.search('\\d+', os.path.basename(path))
        return int(match.group()) if match else 999999
    return sorted(subject_dirs, key=subject_number)

def read_table_auto(path):
    """Read a semicolon-, tab-, or comma-separated table."""
    last_error = None
    for separator in (';', '\t', ','):
        try:
            frame = pd.read_csv(path, sep=separator)
            if frame.shape[1] > 1:
                return frame
        except Exception as error:
            last_error = error
    raise RuntimeError(f'Cannot read table {path!s}; last_error={last_error!r}.')

def require_columns(frame, columns, table_name):
    """Raise an explicit error if required columns are absent."""
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise RuntimeError(f'{table_name} is missing required columns: {missing}.')

def id_sess_to_eeg_sess(id_sess):
    """Map a behavior session such as ``18cl03`` to EEG session ``sess3``."""
    match = re.search('(\\d+)$', str(id_sess))
    if match is None:
        raise RuntimeError(f'Cannot extract session number from id_sess={id_sess!r}.')
    return f'sess{int(match.group(1))}'

def behavior_sessions_to_eeg_sessions(behavior_sessions):
    return [id_sess_to_eeg_sess(session) for session in behavior_sessions]

def get_behavior_sessions_for_subject(behavior, subject_id):
    """Return unique behavior sessions in their original row order."""
    require_columns(behavior, ['id', 'id_sess'], 'behavior table')
    subject_rows = behavior[behavior['id'].astype(int) == int(subject_id)]
    if subject_rows.empty:
        raise RuntimeError(f'No behavior rows found for id={subject_id}.')
    return subject_rows['id_sess'].astype(str).drop_duplicates().tolist()

def get_behavior_blocks_by_sessions(behavior, subject_id, behavior_sessions):
    """Concatenate a subject's behavior blocks in the requested session order."""
    subject_rows = behavior[behavior['id'].astype(int) == int(subject_id)].copy()
    if subject_rows.empty:
        raise RuntimeError(f'No behavior rows found for id={subject_id}.')
    subject_rows['id_sess'] = subject_rows['id_sess'].astype(str)
    available = set(subject_rows['id_sess'].unique())
    requested = [str(session) for session in behavior_sessions]
    missing = [session for session in requested if session not in available]
    if missing:
        raise RuntimeError(f'Behavior table is missing id_sess values: {missing}.')
    blocks = [subject_rows[subject_rows['id_sess'] == session].copy() for session in requested]
    return pd.concat(blocks, axis=0, ignore_index=True)

def find_response_epoch_candidates(subject_dir, response_number):
    """Find clean response-locked epoch files for response 1 or response 2.

    Both compact and underscored filename variants are accepted. Stimulus-locked
    files are never included. Duplicate paths are removed before sorting.
    """
    response_number = int(response_number)
    if response_number not in (1, 2):
        raise ValueError('response_number must be 1 or 2.')
    patterns = ['clean_epochs_response{}_ICA_*.fif'.format(response_number), 'clean_epochs_response_{}_ICA_*.fif'.format(response_number)]
    candidates = []
    for pattern in patterns:
        candidates.extend(glob(os.path.join(str(subject_dir), pattern)))
    return sorted(set(candidates))

def file_has_exact_session(path, session):
    """Match ``sess1`` without accidentally matching ``sess10``."""
    basename = os.path.basename(str(path))
    pattern = f'(?<!\\d){re.escape(str(session))}(?!\\d)'
    return re.search(pattern, basename) is not None

def select_files_by_sessions(files, keep_sessions, name):
    """Select exactly one EEG file per session, preserving session order."""
    files = list(files)
    selected = []
    for session in keep_sessions:
        matches = [path for path in files if file_has_exact_session(path, session)]
        if not matches:
            raise RuntimeError(f'{name}: no EEG file found for {session}.')
        if len(matches) > 1:
            basenames = [os.path.basename(path) for path in matches]
            raise RuntimeError(f'{name}: multiple EEG files matched {session}: {basenames}.')
        selected.append(matches[0])
    return selected

def read_concat_epochs(files, *, baseline, crop_tmin, crop_tmax, resample_hz):
    """Read and concatenate epochs in the supplied file order."""
    file_list = list(files)
    if not file_list:
        raise RuntimeError('No epoch files were supplied.')
    epochs_list = [mne.read_epochs(path, preload=True, verbose=False) for path in file_list]
    if baseline is not None:
        for epochs in epochs_list:
            epochs.apply_baseline(baseline, verbose=False)
    epochs = mne.concatenate_epochs(epochs_list, verbose=False)
    if crop_tmin is not None or crop_tmax is not None:
        epochs.crop(tmin=crop_tmin, tmax=crop_tmax)
    if resample_hz is not None:
        epochs.resample(float(resample_hz), npad='auto', verbose=False)
    return epochs

def strict_length_check(n_task1, n_task2, n_behavior):
    """Reject EEG/behavior mismatches instead of applying silent truncation."""
    lengths = {'Task1 response epochs': int(n_task1), 'Task2 response epochs': int(n_task2), 'Behavior rows': int(n_behavior)}
    if len(set(lengths.values())) != 1:
        raise RuntimeError(f'EEG/behavior length mismatch: {lengths}.')

def validate_target(values, name, n_splits):
    """Return a finite float target and reject invalid regression inputs."""
    target = np.asarray(values, dtype=float)
    if target.ndim != 1:
        raise RuntimeError(f'{name} must be one-dimensional; shape={target.shape}.')
    if not np.isfinite(target).all():
        raise RuntimeError(f'{name} contains missing or nonnumeric values.')
    if np.var(target) <= np.finfo(float).eps:
        raise RuntimeError(f'{name} has zero variance and cannot be decoded.')
    if len(target) < int(n_splits):
        raise RuntimeError(f'{name} has only {len(target)} trials, fewer than n_splits={n_splits}.')
    minimum_trials = 2 * int(n_splits)
    if len(target) < minimum_trials:
        raise RuntimeError(f'{name} needs at least 2 held-out trials per fold for R2; with n_splits={n_splits}, at least {minimum_trials} total trials are required, got {len(target)}.')
    return target

def build_cv_splits(n_samples, n_splits=5, n_repeats=10, random_state=12345):
    """Create deterministic repeated K-fold train/test index pairs."""
    if n_samples < n_splits:
        raise RuntimeError(f'n_samples={n_samples} is smaller than n_splits={n_splits}.')
    cv = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    dummy = np.zeros((n_samples, 1), dtype=float)
    return [(train, test) for train, test in cv.split(dummy)]

def _test_counts(splits, n_samples):
    counts = np.zeros(n_samples, dtype=int)
    for _, test_idx in splits:
        counts[test_idx] += 1
    return counts

def _sem(scores):
    if scores.shape[0] <= 1:
        return np.zeros(scores.shape[1], dtype=float)
    return scores.std(axis=0, ddof=1) / np.sqrt(scores.shape[0])

def run_time_resolved_regression(X, y, times, *, alpha=1.0, n_splits=5, n_repeats=10, random_state=12345, n_jobs=1, verbose=True):
    """
    Fit held-out Ridge regressions independently at every EEG time point.

    ``StandardScaler`` and ``Ridge`` are fitted inside each training fold. The
    held-out predictions from the same fitted models are used to calculate both
    R2 and explained variance, so the auxiliary metric does not require rerunning
    the regression.
    """
    X = np.asarray(X, dtype=float)
    times = np.asarray(times, dtype=float)
    y = validate_target(y, 'regression target', n_splits=n_splits)
    if X.ndim != 3:
        raise RuntimeError(f'X must have shape (trials, channels, times); got {X.shape}.')
    if len(X) != len(y):
        raise RuntimeError(f'X/y length mismatch: X={len(X)}, y={len(y)}.')
    if X.shape[2] != len(times):
        raise RuntimeError(f'X time dimension ({X.shape[2]}) != len(times) ({len(times)}).')
    if not np.isfinite(X).all():
        raise RuntimeError('X contains NaN or infinite EEG values.')
    splits = build_cv_splits(n_samples=len(y), n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    test_counts = _test_counts(splits, len(y))
    if not np.all(test_counts == n_repeats):
        raise RuntimeError(f'Repeated K-fold coverage check failed: each trial should appear in a test fold {n_repeats} times, got range {test_counts.min()}-{test_counts.max()}.')
    n_evaluations = len(splits)
    n_times = X.shape[2]
    r2_scores = np.empty((n_evaluations, n_times), dtype=float)
    ev_scores = np.empty((n_evaluations, n_times), dtype=float)
    for fold_index, (train_idx, test_idx) in enumerate(splits, start=1):
        estimator = make_pipeline(StandardScaler(), Ridge(alpha=float(alpha)))
        slider = SlidingEstimator(estimator, scoring=None, n_jobs=n_jobs, verbose=False)
        slider.fit(X[train_idx], y[train_idx])
        predictions = np.asarray(slider.predict(X[test_idx]), dtype=float)
        expected_shape = (len(test_idx), n_times)
        if predictions.shape != expected_shape:
            raise RuntimeError(f'Unexpected prediction shape {predictions.shape}; expected {expected_shape}.')
        for time_index in range(n_times):
            y_pred = predictions[:, time_index]
            r2_scores[fold_index - 1, time_index] = r2_score(y[test_idx], y_pred)
            ev_scores[fold_index - 1, time_index] = explained_variance_score(y[test_idx], y_pred)
        if verbose:
            print(f'  fold {fold_index:02d}/{n_evaluations}: mean R2={r2_scores[fold_index - 1].mean():.4f}, mean EV={ev_scores[fold_index - 1].mean():.4f}')
    return {'r2_scores': r2_scores, 'r2_mean': r2_scores.mean(axis=0), 'r2_sem': _sem(r2_scores), 'explained_variance_scores': ev_scores, 'explained_variance_mean': ev_scores.mean(axis=0), 'explained_variance_sem': _sem(ev_scores), 'test_counts': test_counts}

def plot_metric_curve(*, times, mean, sem, subject, task_label, target_label, metric_label, save_path):
    """Save one subject-level time-resolved regression figure."""
    times = np.asarray(times)
    mean = np.asarray(mean)
    sem = np.asarray(sem)
    figure, axis = plt.subplots(figsize=(10, 5.5))
    axis.plot(times, mean, linewidth=2.0, label=f'Mean {metric_label}')
    axis.fill_between(times, mean - sem, mean + sem, alpha=0.25, label='SEM')
    axis.axhline(0.0, linestyle='--', linewidth=1.2, label='Baseline = 0')
    axis.axvline(0.0, linestyle=':', linewidth=1.2, label='Response onset')
    axis.set_xlabel('Time (s)')
    axis.set_ylabel(metric_label)
    axis.set_title(f'{subject}: {task_label} EEG -> {target_label}')
    axis.legend(loc='best')
    axis.grid(alpha=0.2)
    figure.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(figure)

def save_alignment_report(*, save_path, subject, behavior_sessions, eeg_sessions, task1_files, task2_files, n_task1, n_task2, n_behavior):
    """Write the actual files, ordering, and trial counts used for one subject."""
    lines = ['================ ALIGNMENT REPORT ================', f'subject = {subject}', f'behavior id_sess order = {behavior_sessions}', f'EEG session order = {eeg_sessions}', '', '[Task1 response files]', *[f'  {os.path.basename(path)}' for path in task1_files], '', '[Task2 response files]', *[f'  {os.path.basename(path)}' for path in task2_files], '', '[Final counts]', f'  Task1 response epochs: {n_task1}', f'  Task2 response epochs: {n_task2}', f'  Behavior rows: {n_behavior}', '', 'FINAL CHECK: OK. EEG and behavior lengths are equal.', '================ END ALIGNMENT REPORT ================']
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text('\n'.join(lines), encoding='utf-8')

def _target_summary(target):
    return {'min': float(np.min(target)), 'max': float(np.max(target)), 'std': float(np.std(target, ddof=0))}

def load_common_settings(script_dir):
    """Load ``common_settings.py`` from likely project locations if available."""
    candidates = [script_dir / 'common_settings.py', script_dir.parent / 'common_settings.py', Path.cwd() / 'common_settings.py', Path.cwd().parent / 'common_settings.py']
    for candidate in candidates:
        if not candidate.is_file():
            continue
        spec = importlib.util.spec_from_file_location('eeg_common_settings', candidate)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        print(f'Loaded common settings: {candidate}')
        return module
    print('WARNING: common_settings.py was not found. Epochs will be used without project baseline/crop settings unless CLI/default values are edited.')
    return None

def _setting(module, name, default=None):
    return getattr(module, name, default) if module is not None else default

def get_response_epoch_settings(settings):
    """Return Task1 and Task2 response-lock baseline/crop settings.

    Task-specific response1/response2 names take priority. When they are absent,
    both tasks use the project's shared baseline_response/tmin_response/
    tmax_response settings.
    """
    shared_baseline = _setting(settings, 'baseline_response', None)
    shared_tmin = _setting(settings, 'tmin_response', -0.5)
    shared_tmax = _setting(settings, 'tmax_response', None)
    task1 = (_setting(settings, 'baseline_response1', shared_baseline), _setting(settings, 'tmin_response1', shared_tmin), _setting(settings, 'tmax_response1', shared_tmax))
    task2 = (_setting(settings, 'baseline_response2', shared_baseline), _setting(settings, 'tmin_response2', shared_tmin), _setting(settings, 'tmax_response2', shared_tmax))
    return (task1, task2)

def run_one_subject(*, subject_dir, behavior, results_root, figures_root, task1_baseline, task1_tmin, task1_tmax, task2_baseline, task2_tmin, task2_tmax, resample_hz, alpha, n_splits, n_repeats, random_state, n_jobs, skip_existing):
    """Run Task1 response->abs1 and Task2 response->abs2 regression for one subject."""
    subject = os.path.basename(os.path.normpath(subject_dir))
    subject_match = re.search('\\d+', subject)
    if subject_match is None:
        raise RuntimeError(f'Cannot extract numeric ID from subject directory {subject!r}.')
    subject_id = int(subject_match.group())
    results_dir = Path(results_root) / subject
    figures_dir = Path(figures_root) / subject
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    npz_path = results_dir / f'{subject}_response_intensity_regression.npz'
    if skip_existing and npz_path.exists():
        return {'subject': subject, 'status': 'skipped_existing', 'message': 'existing NPZ found', 'n_trials': np.nan, 'abs1_min': np.nan, 'abs1_max': np.nan, 'abs1_std': np.nan, 'abs2_min': np.nan, 'abs2_max': np.nan, 'abs2_std': np.nan, 'behavior_sessions': '', 'eeg_sessions': ''}
    print('\n' + '=' * 80)
    print(f'START {subject}')
    print('=' * 80)
    behavior_sessions = get_behavior_sessions_for_subject(behavior, subject_id)
    eeg_sessions = behavior_sessions_to_eeg_sessions(behavior_sessions)
    behavior_aligned = get_behavior_blocks_by_sessions(behavior, subject_id, behavior_sessions)
    require_columns(behavior_aligned, ['id', 'id_sess', 'abs1', 'abs2'], f'behavior rows for {subject}')
    task1_all = find_response_epoch_candidates(subject_dir, 1)
    task2_all = find_response_epoch_candidates(subject_dir, 2)
    if not task1_all:
        raise RuntimeError(f'{subject}: no Task1 response1 epoch files found. Expected clean_epochs_response1_ICA_* or clean_epochs_response_1_ICA_*.')
    if not task2_all:
        raise RuntimeError(f'{subject}: no Task2 response2 epoch files found. Expected clean_epochs_response2_ICA_* or clean_epochs_response_2_ICA_*.')
    task1_files = select_files_by_sessions(task1_all, eeg_sessions, 'Task1 response')
    task2_files = select_files_by_sessions(task2_all, eeg_sessions, 'Task2 response')
    if not len(task1_files) == len(task2_files) == len(behavior_sessions):
        raise RuntimeError(f'Selected EEG file counts do not match behavior session count: Task1={len(task1_files)}, Task2={len(task2_files)}, behavior sessions={len(behavior_sessions)}.')
    print(f'Behavior sessions: {behavior_sessions}')
    print(f'EEG sessions: {eeg_sessions}')
    print('Loading Task1 response epochs...')
    task1_epochs = read_concat_epochs(task1_files, baseline=task1_baseline, crop_tmin=task1_tmin, crop_tmax=task1_tmax, resample_hz=resample_hz)
    print('Loading Task2 response epochs...')
    task2_epochs = read_concat_epochs(task2_files, baseline=task2_baseline, crop_tmin=task2_tmin, crop_tmax=task2_tmax, resample_hz=resample_hz)
    strict_length_check(n_task1=len(task1_epochs), n_task2=len(task2_epochs), n_behavior=len(behavior_aligned))
    alignment_path = results_dir / f'{subject}_alignment_report_response_regression.txt'
    save_alignment_report(save_path=alignment_path, subject=subject, behavior_sessions=behavior_sessions, eeg_sessions=eeg_sessions, task1_files=task1_files, task2_files=task2_files, n_task1=len(task1_epochs), n_task2=len(task2_epochs), n_behavior=len(behavior_aligned))
    abs1 = validate_target(pd.to_numeric(behavior_aligned['abs1'], errors='coerce').to_numpy(), 'abs1', n_splits=n_splits)
    abs2 = validate_target(pd.to_numeric(behavior_aligned['abs2'], errors='coerce').to_numpy(), 'abs2', n_splits=n_splits)
    X_task1 = task1_epochs.get_data(copy=False)
    X_task2 = task2_epochs.get_data(copy=False)
    times_task1 = task1_epochs.times.copy()
    times_task2 = task2_epochs.times.copy()
    print(f'Task1 data shape: {X_task1.shape}; target abs1: {abs1.shape}')
    print(f'Task2 data shape: {X_task2.shape}; target abs2: {abs2.shape}')
    print('\nRunning Task1 response EEG -> abs1 regression...')
    task1_result = run_time_resolved_regression(X_task1, abs1, times_task1, alpha=alpha, n_splits=n_splits, n_repeats=n_repeats, random_state=random_state, n_jobs=n_jobs, verbose=True)
    print('\nRunning Task2 response EEG -> abs2 regression...')
    task2_result = run_time_resolved_regression(X_task2, abs2, times_task2, alpha=alpha, n_splits=n_splits, n_repeats=n_repeats, random_state=random_state, n_jobs=n_jobs, verbose=True)
    plot_metric_curve(times=times_task1, mean=task1_result['r2_mean'], sem=task1_result['r2_sem'], subject=subject, task_label='Task1 response-locked', target_label='abs1', metric_label='Cross-validated R2', save_path=figures_dir / f'{subject}_Task1_Response_abs1_R2.png')
    plot_metric_curve(times=times_task1, mean=task1_result['explained_variance_mean'], sem=task1_result['explained_variance_sem'], subject=subject, task_label='Task1 response-locked', target_label='abs1', metric_label='Explained variance', save_path=figures_dir / f'{subject}_Task1_Response_abs1_explained_variance.png')
    plot_metric_curve(times=times_task2, mean=task2_result['r2_mean'], sem=task2_result['r2_sem'], subject=subject, task_label='Task2 response-locked', target_label='abs2', metric_label='Cross-validated R2', save_path=figures_dir / f'{subject}_Task2_Response_abs2_R2.png')
    plot_metric_curve(times=times_task2, mean=task2_result['explained_variance_mean'], sem=task2_result['explained_variance_sem'], subject=subject, task_label='Task2 response-locked', target_label='abs2', metric_label='Explained variance', save_path=figures_dir / f'{subject}_Task2_Response_abs2_explained_variance.png')
    np.savez_compressed(npz_path, times_t1=times_task1, times_t2=times_task2, abs1=abs1, abs2=abs2, t1_r2_scores=task1_result['r2_scores'], t1_r2_mean=task1_result['r2_mean'], t1_r2_sem=task1_result['r2_sem'], t1_explained_variance_scores=task1_result['explained_variance_scores'], t1_explained_variance_mean=task1_result['explained_variance_mean'], t1_explained_variance_sem=task1_result['explained_variance_sem'], t1_test_counts=task1_result['test_counts'], t2_r2_scores=task2_result['r2_scores'], t2_r2_mean=task2_result['r2_mean'], t2_r2_sem=task2_result['r2_sem'], t2_explained_variance_scores=task2_result['explained_variance_scores'], t2_explained_variance_mean=task2_result['explained_variance_mean'], t2_explained_variance_sem=task2_result['explained_variance_sem'], t2_test_counts=task2_result['test_counts'], behavior_sessions=np.asarray(behavior_sessions, dtype=str), eeg_sessions=np.asarray(eeg_sessions, dtype=str), model_name=np.asarray('StandardScaler -> Ridge', dtype=str), ridge_alpha=np.asarray(alpha, dtype=float), n_splits=np.asarray(n_splits, dtype=int), n_repeats=np.asarray(n_repeats, dtype=int), random_state=np.asarray(random_state, dtype=int), resample_hz=np.asarray(np.nan if resample_hz is None else resample_hz, dtype=float), score_baseline=np.asarray(0.0, dtype=float))
    abs1_stats = _target_summary(abs1)
    abs2_stats = _target_summary(abs2)
    print(f'Saved subject result: {npz_path.resolve()}')
    print(f'DONE {subject}')
    return {'subject': subject, 'status': 'done', 'message': 'success', 'n_trials': int(len(behavior_aligned)), 'abs1_min': abs1_stats['min'], 'abs1_max': abs1_stats['max'], 'abs1_std': abs1_stats['std'], 'abs2_min': abs2_stats['min'], 'abs2_max': abs2_stats['max'], 'abs2_std': abs2_stats['std'], 'behavior_sessions': ','.join(behavior_sessions), 'eeg_sessions': ','.join(eeg_sessions)}

def infer_repo_root(script_path):
    """Infer the repository root for a script placed in scripts/py/3.decoding."""
    resolved = script_path.resolve()
    if len(resolved.parents) >= 4:
        return resolved.parents[3]
    return Path.cwd().resolve()

def build_argument_parser():
    script_path = Path(__file__)
    repo_root = infer_repo_root(script_path)
    parser = argparse.ArgumentParser(description='Batch Task1 response->abs1 and Task2 response->abs2 time-resolved Ridge regression.')
    parser.add_argument('--repo-root', type=Path, default=repo_root)
    parser.add_argument('--clean-eeg-root', type=Path, default=None)
    parser.add_argument('--behavior-path', type=Path, default=None)
    parser.add_argument('--results-root', type=Path, default=None)
    parser.add_argument('--figures-root', type=Path, default=None)
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--n-splits', type=int, default=5)
    parser.add_argument('--n-repeats', type=int, default=10)
    parser.add_argument('--random-state', type=int, default=12345)
    parser.add_argument('--resample-hz', type=float, default=100.0)
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--skip-existing', action='store_true')
    return parser

def main(argv=None):
    args = build_argument_parser().parse_args(argv)
    repo_root = args.repo_root.resolve()
    clean_eeg_root = args.clean_eeg_root.resolve() if args.clean_eeg_root is not None else repo_root / 'data' / 'clean_EEG'
    behavior_path = args.behavior_path.resolve() if args.behavior_path is not None else repo_root / 'data' / 'behavior_for_behavior' / 'data_wide_wmPred.txt'
    results_root = args.results_root.resolve() if args.results_root is not None else repo_root / 'results' / 'response_intensity_regression'
    figures_root = args.figures_root.resolve() if args.figures_root is not None else repo_root / 'figures' / 'response_intensity_regression'
    if args.n_splits < 2:
        raise RuntimeError('n_splits must be at least 2.')
    if args.n_repeats < 1:
        raise RuntimeError('n_repeats must be at least 1.')
    if args.alpha < 0:
        raise RuntimeError('Ridge alpha must be nonnegative.')
    print('================ RESPONSE INTENSITY REGRESSION START ================')
    print(f'repo_root: {repo_root}')
    print(f'clean_eeg_root: {clean_eeg_root}')
    print(f'behavior_path: {behavior_path}')
    print(f'results_root: {results_root}')
    print(f'figures_root: {figures_root}')
    print(f'Ridge alpha={args.alpha}; CV={args.n_splits} folds x {args.n_repeats} repeats; resample={args.resample_hz} Hz')
    behavior = read_table_auto(behavior_path)
    require_columns(behavior, ['id', 'id_sess', 'abs1', 'abs2'], 'behavior table')
    settings = load_common_settings(Path(__file__).resolve().parent)
    task1_settings, task2_settings = get_response_epoch_settings(settings)
    task1_baseline, task1_tmin, task1_tmax = task1_settings
    task2_baseline, task2_tmin, task2_tmax = task2_settings
    print(f'Task1 response epoch settings: baseline={task1_baseline}, crop=({task1_tmin}, {task1_tmax})')
    print(f'Task2 response epoch settings: baseline={task2_baseline}, crop=({task2_tmin}, {task2_tmax})')
    results_root.mkdir(parents=True, exist_ok=True)
    figures_root.mkdir(parents=True, exist_ok=True)
    subject_dirs = get_subject_dirs(clean_eeg_root)
    if not subject_dirs:
        raise RuntimeError(f'No sub* directories found under {clean_eeg_root}.')
    print(f'Found {len(subject_dirs)} subjects:')
    for subject_dir in subject_dirs:
        print(f'  {os.path.basename(subject_dir)}')
    records = []
    summary_path = results_root / 'batch_summary_response_intensity_regression.csv'
    for subject_dir in subject_dirs:
        subject = os.path.basename(subject_dir)
        try:
            record = run_one_subject(subject_dir=subject_dir, behavior=behavior, results_root=str(results_root), figures_root=str(figures_root), task1_baseline=task1_baseline, task1_tmin=task1_tmin, task1_tmax=task1_tmax, task2_baseline=task2_baseline, task2_tmin=task2_tmin, task2_tmax=task2_tmax, resample_hz=args.resample_hz, alpha=args.alpha, n_splits=args.n_splits, n_repeats=args.n_repeats, random_state=args.random_state, n_jobs=args.n_jobs, skip_existing=args.skip_existing)
        except Exception as error:
            print('\n' + '!' * 80)
            print(f'ERROR in {subject}: {error!r}')
            print(traceback.format_exc())
            print('!' * 80)
            record = {'subject': subject, 'status': 'failed', 'message': repr(error), 'n_trials': np.nan, 'abs1_min': np.nan, 'abs1_max': np.nan, 'abs1_std': np.nan, 'abs2_min': np.nan, 'abs2_max': np.nan, 'abs2_std': np.nan, 'behavior_sessions': '', 'eeg_sessions': ''}
        records.append(record)
        pd.DataFrame(records).to_csv(summary_path, index=False, encoding='utf-8-sig')
    summary = pd.DataFrame(records)
    print('\n================ BATCH SUMMARY ================')
    print(summary)
    print(f'Saved batch summary: {summary_path.resolve()}')
    print('================ RESPONSE INTENSITY REGRESSION DONE ================')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())