"""Actual S1-decoder permutation importance on trialwise mean S2 EEG.

The retained 37.0 filename replaces the superseded plotting-only entry.
Every outer fold fits fifteen source-only pipelines at S1 0..140 ms, then
calls sklearn.inspection.permutation_importance on held-out S2 [200,300) ms
EEG means with the original high/low-confidence labels and ROC-AUC scoring.
No old AUC, pattern, significance-window, or importance cache is reused.
"""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import importlib
from importlib.metadata import version, PackageNotFoundError
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from time import perf_counter
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import get_scorer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SCRIPT_DIR = Path(__file__).resolve().parent
CATEGORY = SCRIPT_DIR.name.split('3.decoding_', 1)[-1]
if CATEGORY not in ('discrete', 'nondiscrete'):
    raise RuntimeError('Place 37.0 in its 3.decoding_<category> directory')
PROJECT_ROOT = SCRIPT_DIR.parents[2]
SCHEMA = 'cross-lock-window-permutation-importance-v1'
GROUP_SCHEMA = 'cross-lock-window-permutation-importance-group-v1'
CONDITION = 's1_to_s2_w1_permutation_importance'
LABEL_DEFINITION = 'abs1 >= sub2.w1'
RESULT_ROOT = PROJECT_ROOT / 'results' / ('cross_task_generalization_' + CATEGORY)
GROUP_RESULT_DIR = (PROJECT_ROOT / 'results' / ('group_cross_task_generalization_' + CATEGORY)
                    / 'standard' / CONDITION)
FIGURE_DIR = (PROJECT_ROOT / 'figures' / ('group_cross_task_generalization_' + CATEGORY)
              / 'standard' / CONDITION)
CLEAN_ROOT = PROJECT_ROOT / 'data' / ('clean_' + CATEGORY)
REGION_NAMES = ['Frontal', 'Central', 'Temporal', 'Parietal', 'Occipital', 'Other']
REGION_COLORS = ['#d55e00', '#7b6fb0', '#009e73', '#e69f00', '#0072b2', '#777777']
IDENTITY = dict(train_lock='s1', test_lock='s2', target='w1', scoring='roc_auc',
                label_definition=LABEL_DEFINITION)
CODE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
DEFAULT_SETTINGS = dict(n_splits=100, test_size=.2, random_state=12345, n_repeats=20,
                        n_jobs=1, c_value=1., max_iter=3000)
COMMON_FIELDS = ('schema', 'category', 'train_lock', 'test_lock', 'target', 'scoring',
                 'label_definition', 'n_splits', 'test_size', 'random_state', 'n_repeats',
                 'n_jobs', 'c_value', 'max_iter', 'model_config_json',
                 'source_window', 'target_window', 'source_times', 'target_times',
                 'ch_names', 'classes', 'software_versions_json', 'analysis_code_sha256')
CONFIG_FIELDS = tuple(key for key in COMMON_FIELDS if key not in
                      ('source_times', 'target_times', 'ch_names', 'classes'))


class InsufficientData(ValueError):
    """An insufficient condition with optional auditable matched-label evidence."""
    def __init__(self, message, *, labels=None, trial_keys=None):
        super().__init__(message)
        self.labels = None if labels is None else np.asarray(labels)
        self.trial_keys = None if trial_keys is None else np.asarray(trial_keys)


def _plain(value):
    if isinstance(value, np.ndarray):
        return _plain(value.item()) if value.ndim == 0 else [_plain(x) for x in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def _json(value):
    return json.dumps(_plain(value), sort_keys=True, ensure_ascii=False, allow_nan=False)


def _scalar(bundle, key):
    if key not in bundle or np.asarray(bundle[key]).shape != ():
        raise ValueError('Missing or nonscalar field: ' + key)
    return np.asarray(bundle[key]).item()


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError('%s must be an integer >= %d' % (name, minimum))
    return int(value)


def _options(n_splits, test_size, random_state, n_repeats, n_jobs, c_value, max_iter):
    for name, value in [('n_splits', n_splits), ('n_repeats', n_repeats),
                        ('n_jobs', n_jobs), ('max_iter', max_iter)]:
        _integer(value, name)
    _integer(random_state, 'random_state', 0)
    if random_state >= 2 ** 32:
        raise ValueError('random_state must fit an unsigned 32-bit seed')
    if not np.isfinite(test_size) or not 0. < test_size < 1.:
        raise ValueError('test_size must lie strictly between 0 and 1')
    if not np.isfinite(c_value) or c_value <= 0.:
        raise ValueError('c_value must be finite and positive')


def _time_indices(values, wanted, name):
    times = np.asarray(values, dtype=float)
    if times.ndim != 1 or len(times) < 1 or not np.isfinite(times).all():
        raise ValueError(name + ' must be a finite one-dimensional array')
    ticks = np.rint(times * 100.).astype(np.int64)
    if (not np.allclose(times, ticks / 100., rtol=0., atol=1e-8)
            or (len(ticks) > 1 and not np.all(np.diff(ticks) == 1))):
        raise ValueError(name + ' must be a complete increasing 100 Hz grid')
    indices = np.flatnonzero(np.isin(ticks, wanted))
    if not np.array_equal(ticks[indices], wanted):
        raise ValueError('Missing required samples in ' + name)
    return times, indices


def _names(values, n, name):
    array = np.asarray(values, dtype=str)
    if (array.shape != (n,) or len(np.unique(array)) != n
            or any(not value.strip() for value in array)):
        raise ValueError(name + ' must provide one unique nonempty identity per item')
    return array


def _fingerprint(*arrays):
    digest = hashlib.sha256()
    for value in arrays:
        array = np.ascontiguousarray(value)
        digest.update(str((array.shape, array.dtype.str)).encode('utf-8'))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _software():
    versions = {}
    for package in ('numpy', 'scipy', 'scikit-learn', 'mne'):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = 'not installed'
    return _json(versions)


def _model_config(c_value, max_iter, random_state):
    return _json(dict(scaler='StandardScaler(with_mean=True, with_std=True)',
        classifier='LogisticRegression', solver='liblinear', penalty='l1',
        class_weight='balanced', C=float(c_value), max_iter=int(max_iter),
        random_state=int(random_state)))


def compute_window_importance(X_s1, X_s2, y, s1_times, s2_times, *,
        n_splits=100, test_size=.2, random_state=12345, n_repeats=20,
        n_jobs=1, c_value=1., max_iter=3000, trial_keys=None, ch_names=None,
        progress=None):
    """Fit on source train trials; call the real API only on S2 held-out means."""
    _options(n_splits, test_size, random_state, n_repeats, n_jobs, c_value, max_iter)
    left, right = np.asarray(X_s1, dtype=float), np.asarray(X_s2, dtype=float)
    if (left.ndim != 3 or right.ndim != 3 or left.shape[:2] != right.shape[:2]
            or left.shape[1] < 1 or left.shape[2] < 1 or right.shape[2] < 1):
        raise ValueError('S1/S2 must be aligned (trial, channel, time) arrays')
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError('Nonfinite EEG is not allowed, including outside selected windows')
    n_trials, n_channels = left.shape[:2]
    labels = np.asarray(y)
    if labels.shape != (n_trials,) or labels.dtype.kind not in 'biuf':
        raise ValueError('One numeric binary confidence label is required per shared trial')
    if not np.isfinite(labels).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError('ROC-AUC requires the confirmed original binary confidence labels')
    labels = labels.astype(int)
    keys = _names(np.arange(n_trials).astype(str) if trial_keys is None else trial_keys, n_trials, 'trial_keys')
    channels = _names(['channel%d' % i for i in range(n_channels)] if ch_names is None else ch_names, n_channels, 'ch_names')
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) != 2 or counts.min() < 2:
        raise InsufficientData('Insufficient binary class counts: ' + repr(dict(zip(classes.tolist(), counts.tolist()))),
                               labels=labels, trial_keys=keys)
    full_source, source_indices = _time_indices(s1_times, np.arange(15), 'S1 times')
    full_target, target_indices = _time_indices(s2_times, np.arange(20, 30), 'S2 times')
    if left.shape[2] != len(full_source) or right.shape[2] != len(full_target):
        raise ValueError('An EEG time dimension does not match its time axis')
    # The validated target samples are contiguous. Preserve the original array
    # layout and the exact window-mean reduction used by the input definition.
    target_mean = right[:, :, target_indices[0]:target_indices[-1] + 1].mean(axis=2)
    cv = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=random_state)
    try:
        splits = list(cv.split(left, labels))
    except ValueError as error:
        raise InsufficientData('Cannot construct shared-trial outer CV: ' + str(error),
                               labels=labels, trial_keys=keys) from error
    for train, test in splits:
        if np.intersect1d(train, test).size or len(train) + len(test) != n_trials:
            raise ValueError('Invalid overlapping/incomplete trial partition')
        if np.unique(labels[train]).size != 2 or np.unique(labels[test]).size != 2:
            raise InsufficientData('Both source training and target held-out sets need both classes',
                                   labels=labels, trial_keys=keys)
    seeds = np.random.RandomState((int(random_state) + 104729) % (2 ** 32)).randint(
        0, 2 ** 32 - 1, size=n_splits, dtype=np.uint32)
    baseline = np.empty((n_splits, 15))
    raw = np.empty((n_splits, n_channels, 15, n_repeats))
    means, stds = np.empty(raw.shape[:-1]), np.empty(raw.shape[:-1])
    warning_counts = np.zeros((n_splits, 15), dtype=int)
    n_iter = np.empty((n_splits, 15), dtype=int)
    scaler_means, scaler_scales, coefficients = [np.empty((n_splits, 15, n_channels)) for _ in range(3)]
    intercepts = np.empty((n_splits, 15))
    warning_records = []
    score = get_scorer('roc_auc')
    for fold, (train, test) in enumerate(splits):
        X_target, y_target = target_mean[test], labels[test]
        for ti, source_index in enumerate(source_indices):
            model = make_pipeline(StandardScaler(), LogisticRegression(
                C=float(c_value), solver='liblinear', penalty='l1', class_weight='balanced',
                random_state=int(random_state), max_iter=int(max_iter)))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                model.fit(left[train, :, source_index], labels[train])
            for item in caught:
                is_convergence = issubclass(item.category, ConvergenceWarning)
                warning_counts[fold, ti] += int(is_convergence)
                warning_records.append(dict(fold=fold, source_time_index=ti,
                    category=item.category.__name__, message=str(item.message)))
                warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
            scaler, classifier = model.steps[0][1], model.steps[-1][1]
            scaler_means[fold, ti], scaler_scales[fold, ti] = scaler.mean_, scaler.scale_
            coefficients[fold, ti], intercepts[fold, ti] = classifier.coef_[0], classifier.intercept_[0]
            n_iter[fold, ti] = int(np.max(classifier.n_iter_))
            baseline[fold, ti] = score(model, X_target, y_target)
            # This is the requested sklearn API, with the complete fitted source
            # pipeline and target-trial EEG means, not old AUC cells or weights.
            if progress is not None:
                print('[MODEL %d/15] CV %d/%d S1 %.0f ms -> fixed S2 EEG mean; permutation_importance' %
                      (ti + 1, fold + 1, n_splits, full_source[source_index] * 1000.), flush=True)
            importance = permutation_importance(model, X_target, y_target,
                scoring='roc_auc', n_repeats=n_repeats, n_jobs=n_jobs,
                random_state=int(seeds[fold]))
            raw[fold, :, ti] = importance.importances
            means[fold, :, ti] = importance.importances_mean
            stds[fold, :, ti] = importance.importances_std
        if progress is not None:
            progress(fold + 1, n_splits)
    if (not np.isfinite(raw).all() or not np.isfinite(baseline).all()
            or np.any((baseline < 0.) | (baseline > 1.))
            or not np.allclose(means, raw.mean(axis=-1), rtol=0., atol=1e-12)
            or not np.allclose(stds, raw.std(axis=-1), rtol=0., atol=1e-12)):
        raise ValueError('Invalid permutation-importance outputs')
    return dict(schema=SCHEMA, status='done', category=CATEGORY, **IDENTITY,
        source_times=full_source[source_indices], target_times=full_target[target_indices],
        source_window=np.asarray([0., .15]), target_window=np.asarray([.2, .3]),
        windows_stop_exclusive=True, source_indices=source_indices, target_indices=target_indices,
        source_full_times=full_source, target_full_times=full_target,
        target_window_mean=target_mean, baseline_auc=baseline,
        importance_repeats=raw, importances_mean=means, importances_std=stds,
        subject_importance=means.mean(axis=0), subject_baseline_auc=baseline.mean(axis=0),
        train_indices=np.stack([v[0] for v in splits]), test_indices=np.stack([v[1] for v in splits]),
        permutation_seeds=seeds, labels=labels, classes=np.asarray([0, 1]), positive_class=1,
        trial_keys=keys, ch_names=channels, n_trials=n_trials, n_splits=int(n_splits),
        test_size=float(test_size), random_state=int(random_state), n_repeats=int(n_repeats),
        n_jobs=int(n_jobs), c_value=float(c_value), max_iter=int(max_iter),
        fit_convergence_warning_counts=warning_counts, fit_n_iter=n_iter,
        source_scaler_means=scaler_means, source_scaler_scales=scaler_scales,
        source_standardized_coefficients=coefficients, source_intercepts=intercepts,
        fit_warning_records_json=_json(warning_records),
        model_config_json=_model_config(c_value, max_iter, random_state),
        software_versions_json=_software(), analysis_code_sha256=CODE_SHA256,
        cv_kind='StratifiedShuffleSplit',
        feature_definition='EEG channel; S2 time samples averaged within each trial before scoring',
        importance_definition='baseline target ROC-AUC minus shuffled target ROC-AUC',
        permutation_api='sklearn.inspection.permutation_importance',
        permutation_unit='heldout target trial; one channel column',
        observation_unit='subject', source_fit_only=True,
        input_fingerprint=_fingerprint(left, right, labels, full_source, full_target, keys, channels))


def _analysis_config(settings):
    settings = dict(settings)
    _options(**settings)
    return dict(schema=SCHEMA, category=CATEGORY, **IDENTITY, **settings,
        source_window=np.asarray([0., .15]), target_window=np.asarray([.2, .3]),
        windows_stop_exclusive=True, source_fit_only=True, cv_kind='StratifiedShuffleSplit',
        model_config_json=_model_config(settings['c_value'], settings['max_iter'], settings['random_state']),
        software_versions_json=_software(), analysis_code_sha256=CODE_SHA256,
        permutation_api='sklearn.inspection.permutation_importance',
        permutation_unit='heldout target trial; one channel column',
        feature_definition='EEG channel; S2 time samples averaged within each trial before scoring')


def _validate_analysis_config(bundle):
    if _scalar(bundle, 'schema') != SCHEMA or _scalar(bundle, 'category') != CATEGORY:
        raise ValueError('Wrong corrected analysis schema/category')
    for key, wanted in IDENTITY.items():
        if _scalar(bundle, key) != wanted:
            raise ValueError('Wrong scientific identity: ' + key)
    settings = {key: _scalar(bundle, key) for key in DEFAULT_SETTINGS}
    _options(**settings)
    for key, wanted in [('source_window', [0., .15]), ('target_window', [.2, .3])]:
        array = np.asarray(bundle[key], dtype=float)
        if array.shape != (2,) or not np.allclose(array, wanted, rtol=0., atol=1e-12):
            raise ValueError('Wrong fixed analysis window: ' + key)
    for key in ('windows_stop_exclusive', 'source_fit_only'):
        if _scalar(bundle, key) is not True:
            raise ValueError('Invalid fixed-analysis convention: ' + key)
    for key, wanted in [
            ('cv_kind', 'StratifiedShuffleSplit'),
            ('permutation_api', 'sklearn.inspection.permutation_importance'),
            ('permutation_unit', 'heldout target trial; one channel column'),
            ('feature_definition', 'EEG channel; S2 time samples averaged within each trial before scoring')]:
        if _scalar(bundle, key) != wanted:
            raise ValueError('Wrong analysis definition: ' + key)
    try:
        model = json.loads(_scalar(bundle, 'model_config_json'))
        expected = json.loads(_model_config(settings['c_value'], settings['max_iter'], settings['random_state']))
        software = json.loads(_scalar(bundle, 'software_versions_json'))
    except (ValueError, TypeError) as error:
        raise ValueError('Invalid model/software metadata') from error
    if model != expected or not isinstance(software, dict) or not all(
            key in software for key in ('numpy', 'scipy', 'scikit-learn', 'mne')):
        raise ValueError('Model/software metadata disagrees with the recorded analysis parameters')
    if re.fullmatch(r'[0-9a-fA-F]{64}', str(_scalar(bundle, 'analysis_code_sha256'))) is None:
        raise ValueError('Missing analysis source fingerprint')
    return settings


def _label_skip_reason(labels, settings):
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.dtype.kind not in 'biuf' or not np.isfinite(labels).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError('Skip proof needs the finite original binary matched labels')
    labels = labels.astype(int)
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) != 2 or counts.min() < 2:
        return 'Insufficient original binary class counts'
    try:
        cv = StratifiedShuffleSplit(n_splits=settings['n_splits'], test_size=settings['test_size'],
                                    random_state=settings['random_state'])
        splits = list(cv.split(np.empty((len(labels), 1)), labels))
    except ValueError as error:
        return 'Cannot construct requested shared-trial CV: ' + str(error)
    if any(np.unique(labels[train]).size != 2 or np.unique(labels[test]).size != 2 for train, test in splits):
        return 'Requested source/target split lacks both binary classes'
    return None


def _validate_skip(bundle):
    settings = _validate_analysis_config(bundle)
    if (_scalar(bundle, 'status') != 'skipped'
            or _scalar(bundle, 'skip_kind') != 'insufficient_binary_classes_or_trials'
            or not str(_scalar(bundle, 'reason')).strip()):
        raise ValueError('Invalid scientific skip record')
    labels = np.asarray(bundle['labels'])
    if labels.ndim != 1 or _scalar(bundle, 'n_trials') != len(labels):
        raise ValueError('Skip label count differs from n_trials')
    _names(bundle['trial_keys'], len(labels), 'skip trial_keys')
    proof = _label_skip_reason(labels, settings)
    if proof is None:
        raise ValueError('Claimed insufficient-data skip is not supported by labels and requested CV')
    classes, counts = np.unique(labels.astype(int), return_counts=True)
    expected_counts = {str(int(k)): int(v) for k, v in zip(classes, counts)}
    try:
        recorded_counts = json.loads(_scalar(bundle, 'label_counts_json'))
        evidence = json.loads(_scalar(bundle, 'skip_proof_json'))
    except (TypeError, ValueError) as error:
        raise ValueError('Missing auditable skip evidence') from error
    if (recorded_counts != expected_counts or not isinstance(evidence, dict)
            or evidence.get('n_trials') != len(labels) or evidence.get('class_counts') != expected_counts
            or evidence.get('cv_failure_reason') != proof):
        raise ValueError('Saved skip evidence disagrees with original labels/CV')
    return settings



def _validate_subject(bundle):
    _validate_analysis_config(bundle)
    if _scalar(bundle, 'schema') != SCHEMA or _scalar(bundle, 'status') != 'done':
        raise ValueError('A completed corrected cross-window importance artifact is required')
    for key, value in IDENTITY.items():
        if _scalar(bundle, key) != value:
            raise ValueError('Wrong scientific identity: ' + key)
    for axis, expected in [('source_times', np.arange(15) / 100.),
                           ('target_times', np.arange(20, 30) / 100.)]:
        actual = np.asarray(bundle[axis], dtype=float)
        if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=0., atol=1e-8):
            raise ValueError('Wrong fixed analysis axis: ' + axis)
    _options(*[_scalar(bundle, key) for key in ('n_splits', 'test_size', 'random_state',
              'n_repeats', 'n_jobs', 'c_value', 'max_iter')])
    channels = np.asarray(bundle['ch_names']).astype(str)
    if channels.ndim != 1 or channels.size < 1:
        raise ValueError('Saved channel names must be a nonempty one-dimensional array')
    _names(channels, len(channels), 'ch_names')
    if not np.array_equal(bundle['classes'], [0, 1]):
        raise ValueError('Confidence class orientation must be [0,1]')
    shape = (int(_scalar(bundle, 'n_splits')), len(channels), 15, int(_scalar(bundle, 'n_repeats')))
    raw = np.asarray(bundle['importance_repeats'], dtype=float)
    means, stds = np.asarray(bundle['importances_mean']), np.asarray(bundle['importances_std'])
    if (raw.shape != shape or not np.isfinite(raw).all() or np.any(np.abs(raw) > 1. + 1e-12)
            or means.shape != shape[:-1] or stds.shape != shape[:-1]
            or np.asarray(bundle['subject_importance']).shape != shape[1:3]
            or not np.allclose(means, raw.mean(axis=-1), rtol=1e-9, atol=1e-12)
            or not np.allclose(stds, raw.std(axis=-1), rtol=1e-9, atol=1e-12)
            or not np.allclose(bundle['subject_importance'], means.mean(axis=0), rtol=1e-9, atol=1e-12)):
        raise ValueError('Raw repeats, API means/std or within-subject importance disagree')
    baseline = np.asarray(bundle['baseline_auc'], dtype=float)
    if (baseline.shape != (shape[0], 15) or not np.isfinite(baseline).all()
            or np.any((baseline < 0.) | (baseline > 1.))
            or np.asarray(bundle['subject_baseline_auc']).shape != (15,)
            or not np.allclose(bundle['subject_baseline_auc'], baseline.mean(axis=0), rtol=1e-9, atol=1e-12)):
        raise ValueError('Invalid target baseline AUC')
    labels = np.asarray(bundle['labels'])
    if labels.ndim != 1 or not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError('Invalid saved binary labels')
    n = len(labels)
    if _scalar(bundle, 'n_trials') != n or np.asarray(bundle['target_window_mean']).shape != (n, shape[1]):
        raise ValueError('Saved trial/target EEG mean shape differs from the analysis')
    if not np.isfinite(np.asarray(bundle['target_window_mean'], dtype=float)).all():
        raise ValueError('Invalid saved target EEG means')
    for key in ('train_indices', 'test_indices'):
        values = np.asarray(bundle[key])
        if values.ndim != 2 or values.shape[0] != shape[0] or values.dtype.kind not in 'iu':
            raise ValueError('Invalid CV partition array: ' + key)
    _names(bundle['trial_keys'], n, 'trial_keys')
    for train, test in zip(np.asarray(bundle['train_indices']), np.asarray(bundle['test_indices'])):
        if (train.dtype.kind not in 'iu' or test.dtype.kind not in 'iu'
                or len(np.unique(train)) != len(train) or len(np.unique(test)) != len(test)
                or np.any(train < 0) or np.any(test < 0) or np.any(train >= n) or np.any(test >= n)
                or np.intersect1d(train, test).size or len(train) + len(test) != n
                or np.unique(labels[train]).size != 2 or np.unique(labels[test]).size != 2):
            raise ValueError('Invalid shared-trial held-out partition')
    if (np.asarray(bundle['train_indices']).ndim != 2 or np.asarray(bundle['test_indices']).ndim != 2
            or len(bundle['train_indices']) != shape[0] or len(bundle['test_indices']) != shape[0]):
        raise ValueError('Saved CV split count disagrees with n_splits')
    if np.asarray(bundle['test_indices']).shape[1] != int(np.ceil(_scalar(bundle, 'test_size') * n)):
        raise ValueError('Held-out trial count differs from the requested test_size')
    warning_counts = np.asarray(bundle['fit_convergence_warning_counts'])
    if warning_counts.shape != (shape[0], 15) or warning_counts.dtype.kind not in 'iu' or np.any(warning_counts < 0):
        raise ValueError('Missing or invalid source-model convergence diagnostics')


def summarize_subjects(bundles, expected_subjects=None):
    """Compute group mean/SEM across independent subjects after within-subject averages."""
    bundles = list(bundles)
    if not bundles:
        raise ValueError('No completed subjects supplied')
    by_subject = {}
    for bundle in bundles:
        _validate_subject(bundle)
        subject = str(_scalar(bundle, 'subject'))
        if re.fullmatch(r'sub\d+', subject) is None or subject in by_subject:
            raise ValueError('Invalid or duplicate subject identity')
        by_subject[subject] = bundle
    expected = list(by_subject) if expected_subjects is None else [str(s) for s in expected_subjects]
    if not expected or len(set(expected)) != len(expected) or set(expected) != set(by_subject):
        raise ValueError('Group cohort differs from the expected completed subject set')
    ordered = [by_subject[s] for s in expected]
    first = ordered[0]
    for bundle in ordered[1:]:
        for key in COMMON_FIELDS:
            if key not in bundle or not np.array_equal(np.asarray(first[key]), np.asarray(bundle[key])):
                raise ValueError('Incompatible subject analysis configuration: ' + key)
        for key in ('preprocessing_signature_json', 'analysis_code_sha256'):
            if (key in first) != (key in bundle) or (key in first and _scalar(first, key) != _scalar(bundle, key)):
                raise ValueError('Incompatible source analysis/preprocessing: ' + key)
    maps = np.stack([b['subject_importance'] for b in ordered])
    baseline = np.stack([b['subject_baseline_auc'] for b in ordered])
    n = len(expected)
    sem = lambda values: values.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.full(values.shape[1:], np.nan)
    positions = [np.asarray(b['ch_pos'], dtype=float) for b in ordered if 'ch_pos' in b]
    ch_pos = None
    if len(positions) == n:
        if any(p.shape != (maps.shape[1], 3) or not np.isfinite(p).all() for p in positions):
            raise ValueError('Invalid saved channel coordinates')
        ch_pos = np.mean(positions, axis=0)
    return dict(subjects=np.asarray(expected), subject_importances=maps,
        mean_importance=maps.mean(axis=0), sem_importance=sem(maps),
        subject_baseline_auc=baseline, baseline_auc_mean=baseline.mean(axis=0),
        baseline_auc_sem=sem(baseline), source_times=np.asarray(first['source_times']),
        target_times=np.asarray(first['target_times']), ch_names=np.asarray(first['ch_names']),
        classes=np.asarray([0, 1]), ch_pos=ch_pos,
        config={key: _plain(first[key]) for key in COMMON_FIELDS},
        subject_convergence_warning_counts=np.asarray([np.asarray(b['fit_convergence_warning_counts']).sum() for b in ordered]),
        observation_unit='subject')


def _subject_name(subject):
    if re.fullmatch(r'sub\d+', str(subject)) is None:
        raise ValueError('subject must have the form sub85')
    return str(subject)


def subject_path(result_root, subject):
    subject = _subject_name(subject)
    return Path(result_root) / subject / 'standard' / (subject + '_' + CONDITION + '_' + CATEGORY + '.npz')


def _atomic_npz(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.asarray(value) for key, value in payload.items()}
    if any(array.dtype.hasobject for array in arrays.values()):
        raise ValueError('Object arrays/pickle are forbidden in analysis archives')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=str(path.parent), suffix='.npz', delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **arrays)
        for attempt in range(8):
            try:
                os.replace(str(temporary), str(path))
                break
            except PermissionError:
                if attempt == 7:
                    raise
                import time
                time.sleep(.025 * (attempt + 1))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _read_npz(path):
    content = Path(path).read_bytes()
    with np.load(io.BytesIO(content), allow_pickle=False) as saved:
        bundle = {key: saved[key] for key in saved.files}
    return bundle, hashlib.sha256(content).hexdigest()


@contextmanager
def _project_loader_context():
    old_cwd = Path.cwd()
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    # Refuse cross-category module contamination rather than loading the wrong
    # category's EEG. Normal server CLI processes start with a clean module table.
    for name in ('common_settings', 'utils', 'temporal_inputs', 'cross_generalization_inputs'):
        module = sys.modules.get(name)
        if module is not None and getattr(module, '__file__', None):
            if Path(module.__file__).resolve().parent != SCRIPT_DIR:
                raise RuntimeError('Wrong category module already loaded: ' + name + '; run each category separately')
    try:
        os.chdir(str(SCRIPT_DIR))
        yield
    finally:
        os.chdir(str(old_cwd))


def load_subject_data(subject):
    """Reuse the original common-trial v2 adapter; no significance selection."""
    subject = _subject_name(subject)
    with _project_loader_context():
        inputs = importlib.import_module('cross_generalization_inputs')
        spec = inputs.condition_catalog(['standard'], train_locks=['s1'], test_locks=['s2'], targets=['w1'])[0]
        try:
            loaded = inputs.load_condition(subject, spec, cache={})
        except inputs.InsufficientCondition as error:
            # The standard adapter raises this only for an empty shared-trial
            # intersection/subset. Missing EEG and provenance failures are errors.
            raise InsufficientData(str(error), labels=np.asarray([], dtype=int),
                                   trial_keys=np.asarray([], dtype=str)) from error
        left, right = loaded['train_epochs'], loaded['test_epochs']
        if left.ch_names != right.ch_names:
            raise ValueError('Aligned S1/S2 channel names/order differ')
        X_s1, X_s2 = np.asarray(left.get_data(), dtype=float), np.asarray(right.get_data(), dtype=float)
        if len(X_s1) != len(X_s2) or len(X_s1) != len(loaded['labels']):
            raise ValueError('Shared-trial source/target/label counts differ')
        if loaded['label_definition'] != LABEL_DEFINITION:
            raise ValueError('Wrong confidence label definition')
        metadata = dict(train=loaded['train_metadata'], test=loaded['test_metadata'],
                        shared=loaded['metadata'], behavior_sessions=loaded['behavior_sessions'],
                        eeg_sessions=loaded['eeg_sessions'])
        preproc = {side: {key: _plain(loaded[side + '_metadata'].get(key))
                          for key in ('preprocessing_schema', 'baseline', 'baseline_applied', 'crop', 'resample_hz')}
                   for side in ('train', 'test')}
        positions = np.asarray([ch['loc'][:3] for ch in left.info['chs']], dtype=float)
        return dict(X_s1=X_s1, X_s2=X_s2, y=np.asarray(loaded['labels']),
            s1_times=np.asarray(left.times), s2_times=np.asarray(right.times),
            trial_keys=np.asarray(loaded['trial_keys']), ch_names=np.asarray(left.ch_names),
            ch_pos=positions, metadata_json=_json(metadata),
            preprocessing_signature_json=_json(preproc),
            trial_indices=np.asarray(loaded['trial_indices']))


def _invalidate_related_group(subject, result_root, group_result_dir, figure_dir):
    """Invalidate only this workflow's group that explicitly used this source path."""
    stem = 'group_' + CONDITION + '_' + CATEGORY
    directory, figures = Path(group_result_dir), Path(figure_dir)
    archive = directory / (stem + '.npz')
    if not archive.is_file():
        return
    group, _ = _read_npz(archive)
    if (_scalar(group, 'schema') != GROUP_SCHEMA or _scalar(group, 'category') != CATEGORY
            or 'requested_subjects' not in group or subject not in np.asarray(group['requested_subjects']).tolist()
            or 'subject_sources_json' not in group):
        return
    records = json.loads(_scalar(group, 'subject_sources_json'))
    wanted = subject_path(result_root, subject).resolve()
    if not isinstance(records, list) or not any(
            record.get('subject') == subject and isinstance(record.get('file'), str)
            and Path(record['file']).resolve() == wanted for record in records if isinstance(record, dict)):
        return
    group.update(status='stale', stale_subject=subject,
                 stale_reason='A used subject computation started; rerun the corrected group stage')
    _atomic_npz(archive, group)  # Preserve its original subject arrays for inspection.
    for path in (directory / (stem + '.csv'), directory / (stem + '_subjects.csv'),
                 figures / (stem + '.png')):
        if path.exists():
            path.unlink()



def run_subject(subject, result_root=RESULT_ROOT, *, overwrite=False,
                group_result_dir=GROUP_RESULT_DIR, figure_dir=FIGURE_DIR, **settings):
    """Write only this corrected workflow's subject archive, including failure state."""
    subject = _subject_name(subject)
    parameters = dict(DEFAULT_SETTINGS)
    if set(settings).difference(parameters):
        raise ValueError('Unknown subject setting: ' + ', '.join(sorted(set(settings).difference(parameters))))
    parameters.update(settings)
    _options(**parameters)
    path = subject_path(result_root, subject)
    if path.exists() and not overwrite:
        raise FileExistsError('Corrected subject result exists; use --overwrite or run --stage group: ' + str(path))
    _invalidate_related_group(subject, result_root, group_result_dir, figure_dir)
    payload = dict(_analysis_config(parameters), status='pending', subject=subject)
    _atomic_npz(path, payload)
    try:
        loaded = load_subject_data(subject)
        for key in ('ch_pos', 'metadata_json', 'preprocessing_signature_json', 'trial_indices',
                    'trial_keys', 'ch_names'):
            if key in loaded:
                payload[key] = loaded[key]
        payload['labels'] = np.asarray(loaded['y'])
        before = perf_counter()
        def show_progress(done, total):
            elapsed = perf_counter() - before
            print('[CV %d/%d] %s elapsed=%.1fs remaining~%.1fs' %
                  (done, total, subject, elapsed, elapsed / done * (total - done)), flush=True)
        core_keys = ('X_s1', 'X_s2', 'y', 's1_times', 's2_times', 'trial_keys', 'ch_names')
        print('[START] %s: 15 S1 models -> mean S2 [200,300) ms EEG; true sklearn API' % subject, flush=True)
        computed = compute_window_importance(**{key: loaded[key] for key in core_keys},
                                             progress=show_progress, **parameters)
        payload.update(computed, subject=subject, status='done')
        _atomic_npz(path, payload)
        print('[DONE] ' + str(path), flush=True)
        return dict(subject=subject, status='done', file=str(path))
    except InsufficientData as error:
        labels = error.labels if error.labels is not None else payload.get('labels')
        keys = error.trial_keys if error.trial_keys is not None else payload.get('trial_keys')
        try:
            if labels is None or keys is None:
                raise ValueError('An insufficient-data exclusion needs original matched labels/keys')
            labels = np.asarray(labels)
            _names(keys, len(labels), 'skip trial_keys')
            proof = _label_skip_reason(labels, parameters)
            if proof is None:
                raise ValueError('The original labels support the requested CV; this is not a legal skip')
            classes, counts = np.unique(labels.astype(int), return_counts=True)
            class_counts = {str(int(k)): int(v) for k, v in zip(classes, counts)}
        except Exception as evidence_error:
            payload.update(status='error', error='Unauditable insufficient-data exclusion: ' + str(evidence_error))
            _atomic_npz(path, payload)
            raise ValueError(str(evidence_error)) from error
        payload.update(status='skipped', skip_kind='insufficient_binary_classes_or_trials',
                       reason=str(error), labels=labels.astype(int), trial_keys=np.asarray(keys, dtype=str),
                       n_trials=len(labels), label_counts_json=_json(class_counts),
                       skip_proof_json=_json(dict(n_trials=len(labels), class_counts=class_counts,
                                                  cv_failure_reason=proof)))
        _atomic_npz(path, payload)
        print('[SKIP] %s: %s' % (subject, error), flush=True)
        return dict(subject=subject, status='skipped', reason=str(error), file=str(path))
    except BaseException as error:
        payload.update(status='error', error='%s: %s' % (type(error).__name__, error))
        _atomic_npz(path, payload)
        raise


def region_layout(ch_names, ch_pos=None):
    names = np.asarray(ch_names, dtype=str)
    _names(names, len(names), 'ch_names')
    positions = None if ch_pos is None else np.asarray(ch_pos, dtype=float)
    if positions is not None and (positions.shape != (len(names), 3) or not np.isfinite(positions).all()):
        raise ValueError('Invalid channel coordinates')
    regions = []
    for name in names:
        upper = name.upper()
        region = ('Temporal' if upper.startswith(('FT', 'TP', 'T')) else
                  'Central' if upper.startswith(('FC', 'CP', 'C')) else
                  'Frontal' if upper.startswith(('FP', 'AF', 'F')) else
                  'Occipital' if upper.startswith(('PO', 'O')) else
                  'Parietal' if upper.startswith('P') else 'Other')
        regions.append(region)
    regions = np.asarray(regions)
    groups = []
    for region in REGION_NAMES:
        indices = np.flatnonzero(regions == region).tolist()
        key = ((lambda i: (-float(positions[i, 1]), float(positions[i, 0]), names[i]))
               if positions is not None else (lambda i: names[i]))
        groups.append(np.asarray(sorted(indices, key=key), dtype=int))
    return dict(order=np.concatenate(groups), regions=regions, groups=groups,
                region_names=list(REGION_NAMES), colors=list(REGION_COLORS))


def importance_figure(group, *, montage='standard_1020'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    import mne
    names = np.asarray(group['ch_names']).astype(str)
    positions = group.get('ch_pos')
    layout = region_layout(names, positions)
    if positions is None or not np.any(positions):
        mapping = mne.channels.make_standard_montage(montage).get_positions()['ch_pos']
        missing = [name for name in names if name not in mapping]
        if missing:
            raise ValueError('Missing scalp coordinates: ' + ', '.join(missing))
        positions = np.asarray([mapping[name] for name in names])
    info = mne.create_info(names.tolist(), 100., 'eeg')
    info.set_montage(mne.channels.make_dig_montage(
        ch_pos=dict(zip(names, np.asarray(positions))), coord_frame='head'))
    order = layout['order']
    values = np.asarray(group['mean_importance'])
    maximum = max(float(np.max(np.abs(values))), np.finfo(float).eps)
    centers = np.asarray(group['source_times']) * 1000.
    edges = np.r_[centers[0] - 5., (centers[:-1] + centers[1:]) / 2., centers[-1] + 5.]
    figure = plt.figure(figsize=(15, max(6.5, len(names) * .16)))
    grid = figure.add_gridspec(1, 3, width_ratios=(2.3, 7.4, .28), wspace=.44)
    head, axis, cax = [figure.add_subplot(grid[0, i]) for i in range(3)]
    try:
        mne.viz.plot_sensors(info, kind='topomap', ch_type='eeg', axes=head, show=False,
            title='Scalp display groups', ch_groups=layout['groups'],
            cmap=ListedColormap(layout['colors']), pointsize=25, linewidth=1.2)
        head.legend(handles=[Patch(facecolor=color, label=name) for name, color, indices
            in zip(layout['region_names'], layout['colors'], layout['groups']) if len(indices)],
            loc='upper center', bbox_to_anchor=(.5, -.05), fontsize=8, frameon=False)
        image = axis.pcolormesh(edges, np.arange(len(order) + 1) - .5, values[order],
            cmap='RdBu_r', vmin=-maximum, vmax=maximum, shading='flat', rasterized=True)
        axis.set(ylim=(len(order) - .5, -.5), xlim=(edges[0], edges[-1]),
                 xlabel='S1 decoder training time (ms)')
        axis.set_yticks(np.arange(len(order)))
        axis.set_yticklabels(names[order], fontsize=7)
        axis.set_xticks(centers[::2])
        start = 0
        for region, color, indices in zip(layout['region_names'], layout['colors'], layout['groups']):
            if not len(indices):
                continue
            stop = start + len(indices)
            if start:
                axis.axhline(start - .5, color='0.25', linewidth=1.3)
            axis.text(-.14, (start + stop - 1) / 2., region,
                transform=axis.get_yaxis_transform(), color=color, ha='right', va='center',
                fontsize=10, fontweight='bold')
            for tick in axis.get_yticklabels()[start:stop]:
                tick.set_color(color)
            start = stop
        figure.colorbar(image, cax=cax).set_label('Permutation importance (decrease in ROC AUC)')
        heading = ('S1 -> S2 | w1 | %s | n=%d subjects\n'
                   '15 source decoders at 0-140 ms; target EEG mean in S2 [200,300) ms' %
                   (CATEGORY, len(group['subjects'])))
        counts = np.asarray(group['subject_convergence_warning_counts'])
        if np.any(counts > 0):
            heading += '\nSource-fit convergence warnings: %d (inspect saved diagnostics)' % int(counts.sum())
        figure.suptitle(heading, fontsize=12)
        figure.text(.5, .025, 'Actual sklearn.inspection.permutation_importance on held-out S2 EEG means.\n'
                    'Signed AUC decrease; no channel-wise significance test. Scalp groups are display labels.',
                    ha='center', va='bottom', fontsize=9)
        figure.subplots_adjust(left=.045, right=.93, top=.86, bottom=.12)
        return figure
    except BaseException:
        plt.close(figure)
        raise


def _csv(path, rows, fields):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8-sig', newline='',
                dir=str(path.parent), suffix='.csv', delete=False) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(str(temporary), str(path))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def run_group(subjects, result_root=RESULT_ROOT, group_result_dir=GROUP_RESULT_DIR,
              figure_dir=FIGURE_DIR, *, overwrite=False, montage='standard_1020', expected_settings=None):
    """Missing/error/pending subjects prevent a successful group; explicit skips are audited."""
    subjects = [_subject_name(s) for s in subjects]
    if not subjects or len(set(subjects)) != len(subjects):
        raise ValueError('Select a distinct complete subject cohort')
    if expected_settings is not None:
        if set(expected_settings).difference(DEFAULT_SETTINGS):
            raise ValueError('Unknown requested group analysis setting')
        _options(**dict(DEFAULT_SETTINGS, **expected_settings))
    directory, figure_directory = Path(group_result_dir), Path(figure_dir)
    directory.mkdir(parents=True, exist_ok=True)
    figure_directory.mkdir(parents=True, exist_ok=True)
    stem = 'group_' + CONDITION + '_' + CATEGORY
    archive, table = directory / (stem + '.npz'), directory / (stem + '.csv')
    cohort_file, figure_path = directory / (stem + '_subjects.csv'), figure_directory / (stem + '.png')
    owned = [archive, table, cohort_file, figure_path]
    if any(path.exists() for path in owned) and not overwrite:
        raise FileExistsError('Corrected group output exists; pass --overwrite')
    payload = dict(schema=GROUP_SCHEMA, status='pending', category=CATEGORY, **IDENTITY,
                   requested_subjects=np.asarray(subjects), observation_unit='subject',
                   no_channel_significance_test=True)
    _atomic_npz(archive, payload)
    try:
        for path in [table, cohort_file, figure_path]:
            if path.exists():
                path.unlink()
        bundles, records, sources = [], [], []
        errors = []
        reference_config = None
        for subject in subjects:
            path = subject_path(result_root, subject)
            try:
                bundle, digest = _read_npz(path)
                if (_scalar(bundle, 'schema') != SCHEMA or _scalar(bundle, 'category') != CATEGORY
                        or _scalar(bundle, 'subject') != subject):
                    raise ValueError('Wrong corrected subject schema/category/identity')
                recorded_settings = _validate_analysis_config(bundle)
                if expected_settings is not None:
                    for key, wanted in expected_settings.items():
                        if recorded_settings[key] != wanted:
                            raise ValueError('Requested group setting differs from subject: ' + key)
                current_config = {key: _plain(bundle[key]) for key in CONFIG_FIELDS}
                if reference_config is not None and current_config != reference_config:
                    raise ValueError('Requested done/skipped subjects used incompatible analysis configurations')
                reference_config = current_config
                status = str(_scalar(bundle, 'status'))
                sources.append(dict(subject=subject, file=str(path.resolve()), sha256=digest))
                if status == 'skipped':
                    _validate_skip(bundle)
                    records.append(dict(subject=subject, status='skipped', reason=str(_scalar(bundle, 'reason'))))
                elif status == 'done':
                    _validate_subject(bundle)
                    bundles.append(bundle)
                    records.append(dict(subject=subject, status='done', reason=''))
                else:
                    raise ValueError('Subject is ' + status)
            except Exception as error:
                errors.append(subject + ': ' + str(error))
                records.append(dict(subject=subject, status='error', reason=str(error)))
        payload.update(subject_status_json=_json(records), subject_sources_json=_json(sources))
        _csv(cohort_file, records, ('subject', 'status', 'reason'))
        if errors:
            raise RuntimeError('Incomplete corrected subject cohort: ' + '; '.join(errors))
        if not bundles:
            payload.update(status='not_estimable', reason='Every requested subject legitimately skipped')
            _atomic_npz(archive, payload)
            return dict(status='not_estimable', result_file=str(archive), figure_file=None)
        if len(bundles) < 2:
            raise InsufficientData('Group SEM requires at least two completed independent subjects')
        expected = [r['subject'] for r in records if r['status'] == 'done']
        group = summarize_subjects(bundles, expected_subjects=expected)
        layout = region_layout(group['ch_names'], group['ch_pos'])
        payload.update({key: value for key, value in group.items() if key not in ('config', 'ch_pos')})
        payload.update(ch_pos=group['ch_pos'] if group['ch_pos'] is not None else np.empty((0, 3)),
            config_json=_json(group['config']), row_order=layout['order'], regions=layout['regions'],
            region_names=np.asarray(layout['region_names']), region_colors=np.asarray(layout['colors']),
            source_window=np.asarray([0., .15]), target_window=np.asarray([.2, .3]),
            windows_stop_exclusive=True)
        rows = []
        for row, channel in enumerate(layout['order']):
            for ti, source_time in enumerate(group['source_times']):
                rows.append(dict(channel=str(group['ch_names'][channel]), region=str(layout['regions'][channel]),
                    row_index=row, source_time=float(source_time), target_tmin=.2, target_tmax_exclusive=.3,
                    n_subjects=len(expected), mean_importance=float(group['mean_importance'][channel, ti]),
                    sem_importance=float(group['sem_importance'][channel, ti]),
                    mean_baseline_auc=float(group['baseline_auc_mean'][ti]),
                    sem_baseline_auc=float(group['baseline_auc_sem'][ti])))
        _csv(table, rows, ('channel', 'region', 'row_index', 'source_time', 'target_tmin',
             'target_tmax_exclusive', 'n_subjects', 'mean_importance', 'sem_importance',
             'mean_baseline_auc', 'sem_baseline_auc'))
        import matplotlib.pyplot as plt
        figure = importance_figure(group, montage=montage)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=str(figure_directory), suffix='.png', delete=False) as handle:
                temporary = Path(handle.name)
            figure.savefig(str(temporary), dpi=180)
            os.replace(str(temporary), str(figure_path))
        finally:
            plt.close(figure)
            if temporary is not None and temporary.exists():
                temporary.unlink()
        payload.update(status='done', error='', figure_file=str(figure_path))
        _atomic_npz(archive, payload)
        print('[GROUP DONE] ' + str(archive), flush=True)
        return dict(status='done', result_file=str(archive), figure_file=str(figure_path))
    except BaseException as error:
        for path in (table, figure_path):
            if path.exists():
                path.unlink()
        payload.update(status='error', error='%s: %s' % (type(error).__name__, error))
        _atomic_npz(archive, payload)
        raise


def _subjects(selection):
    if selection is None:
        if not CLEAN_ROOT.is_dir():
            raise FileNotFoundError('Missing category EEG root: ' + str(CLEAN_ROOT))
        selection = [p.name for p in CLEAN_ROOT.iterdir() if p.is_dir() and re.fullmatch(r'sub\d+', p.name)]
    values = [_subject_name(s) for s in selection]
    if not values or len(set(values)) != len(values):
        raise ValueError('Select a nonempty distinct subject list, or check clean-data subdirectories')
    return sorted(values, key=lambda value: int(value[3:]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('all', 'subject', 'group'), default='all')
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument('--subject', help='One subXX; requires --stage subject.')
    cohort.add_argument('--subjects', nargs='+', help='Explicit full cohort; default discovers clean-data directories.')
    parser.add_argument('--result-root', type=Path, default=RESULT_ROOT)
    parser.add_argument('--group-result-dir', type=Path, default=GROUP_RESULT_DIR)
    parser.add_argument('--figure-dir', type=Path, default=FIGURE_DIR)
    parser.add_argument('--n-splits', type=int, default=100)
    parser.add_argument('--test-size', type=float, default=.2)
    parser.add_argument('--random-state', type=int, default=12345)
    parser.add_argument('--n-repeats', type=int, default=20)
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--c-value', type=float, default=1.)
    parser.add_argument('--max-iter', type=int, default=3000)
    parser.add_argument('--montage', default='standard_1020')
    parser.add_argument('--overwrite', action='store_true', help='Replace only corrected-workflow outputs; no old-cache reuse.')
    args = parser.parse_args(argv)
    if args.subject and args.stage != 'subject':
        parser.error('--subject requires --stage subject; use --subjects for an explicit group cohort')
    settings = {key: getattr(args, key) for key in
        ('n_splits', 'test_size', 'random_state', 'n_repeats', 'n_jobs', 'c_value', 'max_iter')}
    try:
        _options(**settings)
        subjects = _subjects([args.subject] if args.subject else args.subjects)
    except Exception as error:
        print('[ERROR] ' + str(error), flush=True)
        return 1
    failed = False
    if args.stage in ('all', 'subject'):
        for subject in subjects:
            try:
                run_subject(subject, args.result_root, overwrite=args.overwrite,
                    group_result_dir=args.group_result_dir, figure_dir=args.figure_dir, **settings)
            except KeyboardInterrupt:
                print('[ERROR] Subject interrupted; no completed replacement is retained', flush=True)
                return 130
            except Exception as error:
                failed = True
                print('[ERROR] %s: %s' % (subject, error), flush=True)
    if args.stage in ('all', 'group'):
        try:
            run_group(subjects, args.result_root, args.group_result_dir, args.figure_dir,
                      overwrite=args.overwrite, montage=args.montage, expected_settings=settings)
        except KeyboardInterrupt:
            print('[ERROR] Group interrupted; no completed replacement is retained', flush=True)
            return 130
        except Exception as error:
            failed = True
            print('[GROUP ERROR] ' + str(error), flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())

