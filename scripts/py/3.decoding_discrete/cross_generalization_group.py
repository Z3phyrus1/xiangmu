"""Subject-level rectangular cross-lock generalization and paired group tests.

Rows are training-lock time and columns testing-lock time. Every independent
subject contributes one CV-averaged matrix; neither CV splits nor time cells
are independent observations. Cluster correction covers one full rectangular
time grid per test, not the collection of different targets or conditions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

import common_settings as CS
import utils
import temporal_group as _temporal
from cross_generalization import atomic_save_npz

CATEGORY = Path(__file__).resolve().parent.name.split('3.decoding_', 1)[1]
SCHEMA = 'functional-cross-lock-generalization-v1'
GROUP_SCHEMA = 'functional-cross-lock-group-v1'
INPUT_ROOT = Path(CS.RESULTS_ROOT) / ('cross_task_generalization_' + CATEGORY)
RESULT_ROOT = Path(CS.RESULTS_ROOT) / ('group_cross_task_generalization_' + CATEGORY)
FIGURE_ROOT = Path(CS.FIGURES_ROOT) / ('group_cross_task_generalization_' + CATEGORY)
PAIRS = (('s1', 'r1'), ('s1', 's2'), ('r1', 's2'))
IDENTITY_KEYS = ('family', 'condition', 'lock', 'train_lock', 'test_lock', 'target', 'subset', 'session_set')
SIDE_KEYS = tuple(side + '_' + field for side in ('train', 'test') for field in (
    'preprocessing_schema', 'baseline', 'baseline_applied', 'crop', 'resample_hz'))
MATCH_KEYS = IDENTITY_KEYS + ('category', 'scoring', 'chance_level', 'label_definition',
    'source', 'model_kind', 'model_json', 'n_splits', 'test_size', 'random_state', 'cv_kind', 'ch_names') + SIDE_KEYS
OPTIONAL_MATCH_KEYS = ('subset_definition', 'difficulty_threshold', 'abs2_filter_threshold',
                       'min_class', 'min_class_n', 'minimum_class', 'min_trials', 'requested_inner_cv')
CONTRAST_RULES = {'confidence_conditioned': ('subset', 'high', 'low'),
                  'confidence_by_difficulty': ('subset', 'hard', 'easy'),
                  'session_compare': ('session_set', 'late', 'early'),
                  'session_legacy': ('session_set', 'late', 'early')}
EXCLUSION_COLUMNS = ('subject', 'file', 'status', 'reason')
_scalar = _temporal._scalar
_finite_array = _temporal._finite_array
_equal = _temporal._equal
_json = _temporal._json
_subject_names = _temporal._subject_names
_sort_subject = _temporal._sort_subject
_write_csv = _temporal._write_csv
_validate_stat_options = _temporal._validate_stat_options
run_cluster_test = _temporal.run_cluster_test


def _plain(value):
    if isinstance(value, np.ndarray):
        return _plain(value.item()) if value.ndim == 0 else [_plain(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _inventory(input_root):
    identities = {}
    if input_root.is_dir():
        for path in sorted(input_root.rglob('*.npz')):
            try:
                with np.load(path, allow_pickle=False) as bundle:
                    if _scalar(bundle, 'schema') != SCHEMA:
                        continue
                    identity = tuple(str(_scalar(bundle, key)) for key in ('subject', 'family', 'condition'))
                identities.setdefault(identity, []).append(path)
            except Exception:
                pass  # A corrupt canonical file is still read and audited below.
    return identities


def _validate_spec(spec):
    missing = [key for key in IDENTITY_KEYS + ('scoring', 'chance_level') if key not in spec]
    if missing:
        raise ValueError('Incomplete cross-lock condition: ' + ', '.join(missing))
    if (spec['train_lock'], spec['test_lock']) not in PAIRS or spec['lock'] != spec['train_lock']:
        raise ValueError('Only S1->R1, S1->S2 and R1->S2 cross-lock directions are supported')
    if (spec['scoring'] not in ('roc_auc', 'r2')
            or spec['chance_level'] != (.5 if spec['scoring'] == 'roc_auc' else 0.)):
        raise ValueError('Cross-lock scoring/reference level is invalid')
    condition = '{train_lock}_to_{test_lock}_{target}_{subset}_{session_set}'.format(**spec)
    if spec['condition'] != condition:
        raise ValueError('Cross-lock condition name disagrees with direction/target/subset/session')
    if any(re.fullmatch(r'[A-Za-z0-9_]+', str(spec[key])) is None for key in IDENTITY_KEYS):
        raise ValueError('Unsafe cross-lock condition identifier')


def _label_equal(left, right, target):
    if target == "w1":
        return utils.confidence_auc_partition_rule(left) == utils.confidence_auc_partition_rule(right)
    return _equal(left, right)


def _validate_confidence_subset(metadata, spec):
    if spec.get("subset") in ("high", "low"):
        expected = "abs1 >= sub2.w1" if spec["subset"] == "high" else "abs1 < sub2.w1"
        if metadata.get("subset_definition") != expected:
            raise ValueError("Legacy or missing confidence subset direction: explicitly remap conditions or rerun")
    if spec.get("target") == "confidence2" and not str(metadata.get("label_definition", "")).startswith("abs2 >= "):
        raise ValueError("Legacy confidence2 labels require rerunning the explicit abs2 target")


def _metadata_differences(left, right, paired=False):
    ignored = {'condition', 'subset', 'session_set', 'random_state', 'label_definition', 'subset_definition'} if paired else set()
    return [key for key in MATCH_KEYS + OPTIONAL_MATCH_KEYS
            if key not in ignored and not (_label_equal(left.get(key), right.get(key), left.get("target"))
                if key == "label_definition" else _equal(left.get(key), right.get(key)))]


def _validate_side(saved, metadata, side, axis):
    baseline = _finite_array(saved, side + '_baseline')
    crop = _finite_array(saved, side + '_crop')
    metadata[side + '_baseline'] = baseline
    metadata[side + '_crop'] = crop
    if baseline.shape not in ((0,), (2,)) or (baseline.size and baseline[0] >= baseline[1]):
        raise ValueError('Invalid ' + side + ' baseline')
    applied = bool(_scalar(saved, side + '_baseline_applied'))
    metadata[side + '_baseline_applied'] = applied
    if applied != bool(baseline.size):
        raise ValueError(side + ' baseline_applied disagrees with the saved baseline')
    if crop.shape != (2,) or crop[0] >= crop[1]:
        raise ValueError('Invalid ' + side + ' crop')
    rate = metadata[side + '_resample_hz']
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError('Invalid ' + side + ' resample_hz')
    if not str(metadata[side + '_preprocessing_schema']).strip():
        raise ValueError('Missing ' + side + ' preprocessing schema')
    side_input = json.loads(str(_scalar(saved, side + '_input_metadata_json')))
    if not isinstance(side_input, dict):
        raise ValueError(side + '_input_metadata_json must be an object')
    if 'lock' in side_input and side_input['lock'] != metadata[side + '_lock']:
        raise ValueError(side + ' input metadata has the wrong lock identity')
    tolerance_key = side + '_crop_tolerance_s'
    tolerance = (_scalar(saved, tolerance_key) if tolerance_key in saved
                 else side_input.get('crop_tolerance_s', .51 / rate))
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Invalid ' + side + ' crop precision')
    if axis[0] < crop[0] - tolerance - 1e-12 or axis[-1] > crop[1] + tolerance + 1e-12:
        raise ValueError(side + ' time axis lies outside saved crop')
    return side_input


def _read_subject(path, subject, spec):
    with np.load(path, allow_pickle=False) as saved:
        if _scalar(saved, 'schema') != SCHEMA:
            raise ValueError('Unsupported schema: cross-lock artifacts are required, not same-lock results')
        if _scalar(saved, 'category') != CATEGORY or _scalar(saved, 'subject') != subject:
            raise ValueError('Subject/category identity disagrees with its expected folder')
        for key in IDENTITY_KEYS:
            if _scalar(saved, key) != spec[key]:
                raise ValueError('Cross-lock direction/target/condition identity mismatch: ' + key)
        status = str(_scalar(saved, 'status'))
        if status != 'done':
            if status not in ('skipped', 'error'):
                raise ValueError('Unsupported subject status: ' + status)
            reason = str(_scalar(saved, 'reason')) if 'reason' in saved else str(_scalar(saved, 'message'))
            return None, None, None, status, reason, None
        array_keys = ('scores_raw', 'scores_mean', 'scores_sem', 'labels', 'trial_keys', 'trial_indices',
                      'train_indices', 'test_indices', 'train_times', 'test_times', 'ch_names')
        missing = [key for key in array_keys if key not in saved]
        if missing:
            raise ValueError('Missing required arrays: ' + ', '.join(missing))
        nonscalars = {'ch_names', 'train_baseline', 'test_baseline', 'train_crop', 'test_crop'}
        metadata = {key: _scalar(saved, key) for key in MATCH_KEYS if key not in nonscalars}
        metadata.update({key: _scalar(saved, key) for key in OPTIONAL_MATCH_KEYS if key in saved})
        _validate_confidence_subset(metadata, spec)
        for key in ('scoring', 'chance_level', 'label_definition', 'source', 'model_kind'):
            if key in spec and not (_label_equal(metadata[key], spec[key], spec.get("target"))
                    if key == "label_definition" else _equal(metadata[key], spec[key])):
                raise ValueError('Expected target/model identity mismatch: ' + key)
        scoring = metadata['scoring']
        if scoring not in ('roc_auc', 'r2') or metadata['chance_level'] != (.5 if scoring == 'roc_auc' else 0.):
            raise ValueError('Invalid scoring/reference level')
        if not str(metadata['label_definition']).strip():
            raise ValueError('Empty label definition')
        model = json.loads(metadata['model_json'])
        if not isinstance(model, dict) or not model:
            raise ValueError('model_json must describe nonempty estimator parameters')
        metadata['model_json'] = _json(model)
        n_splits = metadata['n_splits']
        if isinstance(n_splits, bool) or not isinstance(n_splits, (int, np.integer)) or n_splits < 1:
            raise ValueError('Invalid n_splits')
        random_state = metadata['random_state']
        if isinstance(random_state, bool) or not isinstance(random_state, (int, np.integer)) or not 0 <= random_state < 2 ** 32:
            raise ValueError('Invalid subject random_state')
        if not np.isfinite(metadata['test_size']) or not 0 < metadata['test_size'] < 1:
            raise ValueError('Invalid subject test_size')
        expected_cv = 'StratifiedShuffleSplit' if scoring == 'roc_auc' else 'ShuffleSplit'
        if metadata['cv_kind'] != expected_cv:
            raise ValueError('CV kind does not match scoring')
        channels = np.asarray(saved['ch_names'])
        if (channels.ndim != 1 or not channels.size or channels.dtype.kind not in 'US'
                or len(np.unique(channels)) != len(channels) or np.any(np.char.str_len(channels) == 0)):
            raise ValueError('Invalid or duplicate channel names')
        metadata['ch_names'] = channels.astype(str)
        times = {key: _finite_array(saved, key) for key in ('train_times', 'test_times')}
        side_inputs = {}
        for side in ('train', 'test'):
            axis = times[side + '_times']
            if axis.ndim != 1 or axis.size < 1 or np.any(np.diff(axis) <= 0):
                raise ValueError(side + ' time axis must be finite and increasing')
            side_inputs[side] = _validate_side(saved, metadata, side, axis)
        shape = (len(times['train_times']), len(times['test_times']))
        raw, mean, sem = [_finite_array(saved, key) for key in ('scores_raw', 'scores_mean', 'scores_sem')]
        if raw.shape != (n_splits,) + shape or mean.shape != shape or sem.shape != shape:
            raise ValueError('Score shape does not match CV count and both rectangular axes')
        if scoring == 'roc_auc' and (np.any(raw < 0) or np.any(raw > 1)):
            raise ValueError('AUC scores must lie within [0,1]')
        expected_sem = raw.std(axis=0, ddof=1) / np.sqrt(n_splits) if n_splits > 1 else np.zeros(shape)
        if (not np.allclose(raw.mean(axis=0), mean, rtol=1e-7, atol=1e-10)
                or not np.allclose(expected_sem, sem, rtol=1e-7, atol=1e-10)):
            raise ValueError('Saved CV mean/SEM disagrees with raw folds')
        labels = _finite_array(saved, 'labels')
        if labels.ndim != 1 or not labels.size:
            raise ValueError('Invalid shared aligned labels')
        if scoring == 'roc_auc':
            if not np.array_equal(np.unique(labels), [0., 1.]):
                raise ValueError('AUC labels must contain both binary classes')
            if 'classes' not in saved or not np.array_equal(np.asarray(saved['classes']), [0, 1]):
                raise ValueError('AUC class orientation must be ordered [0,1]')
        elif np.unique(labels).size < 2:
            raise ValueError('Regression labels have zero variance')
        n_trials = len(labels)
        if _scalar(saved, 'n_trials') != n_trials:
            raise ValueError('n_trials does not match shared labels')
        keys, original = np.asarray(saved['trial_keys']), np.asarray(saved['trial_indices'])
        if (keys.shape != labels.shape or keys.dtype.kind not in 'US' or len(np.unique(keys)) != n_trials
                or np.any(np.char.str_len(keys) == 0)):
            raise ValueError('Shared trial keys must be unique, nonempty and match labels')
        if (original.shape != labels.shape or original.dtype.kind not in 'iu' or np.any(original < 0)
                or len(np.unique(original)) != n_trials):
            raise ValueError('Invalid selected original trial indices')
        train, test = [np.asarray(saved[key]) for key in ('train_indices', 'test_indices')]
        for name, indices in (('train_indices', train), ('test_indices', test)):
            if (indices.ndim != 2 or indices.shape[0] != n_splits or not indices.shape[1]
                    or indices.dtype.kind not in 'iu' or np.any(indices < 0) or np.any(indices >= n_trials)):
                raise ValueError('Invalid cross-lock ' + name)
        if test.shape[1] != int(np.ceil(metadata['test_size'] * n_trials)):
            raise ValueError('Held-out trial count differs from test_size')
        for train_row, test_row in zip(train, test):
            if (len(np.unique(train_row)) != len(train_row) or len(np.unique(test_row)) != len(test_row)
                    or np.intersect1d(train_row, test_row).size or len(train_row) + len(test_row) != n_trials):
                raise ValueError('Training and testing trial partitions overlap or do not cover shared trials')
            if np.unique(labels[train_row]).size < 2 or np.unique(labels[test_row]).size < 2:
                raise ValueError('A train/test partition lacks target variation')
        fingerprints = {}
        for key in ('input_fingerprint', 'train_input_fingerprint', 'test_input_fingerprint'):
            value = str(_scalar(saved, key))
            if not value.strip():
                raise ValueError('Empty cross-lock data fingerprint: ' + key)
            fingerprints[key] = value
        for key in ('difficulty_threshold', 'abs2_filter_threshold'):
            if key in metadata and not np.isfinite(metadata[key]):
                raise ValueError('Nonfinite filter threshold: ' + key)
        for key in OPTIONAL_MATCH_KEYS:
            if key in spec and (key not in metadata or not _equal(metadata[key], spec[key])):
                raise ValueError('Expected condition configuration mismatch: ' + key)
        provenance = dict(subject=subject, file=str(path.resolve()), sha256=_digest(path),
                          metadata=_plain(metadata), **fingerprints)
        if spec['target'] == 'w1':
            polarity = utils.confidence_rule_polarity(metadata['label_definition'])
            provenance.update(confidence_polarity=polarity, positive_class='high' if polarity=='high_ge' else 'low')
        provenance.update(n_trials=n_trials, train_input_metadata=side_inputs['train'],
                          test_input_metadata=side_inputs['test'], trial_keys=keys.tolist(),
                          trial_indices=original.tolist(), labels=labels.tolist(),
                          train_indices=train.tolist(), test_indices=test.tolist())
        for key in ('behavior_sessions', 'eeg_sessions', 'actual_inner_cv', 'n_jobs',
                    'convergence_warning_count', 'convergence_warning_counts'):
            if key in saved:
                provenance[key] = _plain(np.asarray(saved[key]))
        for key in ('input_metadata_json', 'warning_records_json'):
            if key in saved:
                provenance[key[:-5]] = json.loads(str(_scalar(saved, key)))
    return mean, times, metadata, 'done', '', provenance


def collect_condition(input_root, spec, subjects=None, _index=None):
    """Read one matrix per subject and audit every missing/rejected artifact."""
    _validate_spec(spec)
    input_root = Path(input_root)
    selected = _subject_names(input_root, subjects)
    index = _inventory(input_root) if _index is None else _index
    means, included, excluded, provenance = [], [], [], []
    reference, times = None, None
    for subject in selected:
        expected = input_root / subject / spec['family'] / (
            '%s_%s_cross_generalization_%s.npz' % (subject, spec['condition'], CATEGORY))
        paths = set(index.get((subject, spec['family'], spec['condition']), []))
        if expected.is_file():
            paths.add(expected)
        if not paths:
            excluded.append(dict(subject=subject, file=str(expected), status='missing', reason='Missing expected cross-lock artifact'))
            continue
        if len(paths) > 1:
            excluded.append(dict(subject=subject, file=';'.join(str(path) for path in sorted(paths)), status='error', reason='Duplicate cross-lock identity; all copies excluded'))
            continue
        path = next(iter(paths))
        try:
            if path != expected:
                raise ValueError('Cross-lock artifact is outside its canonical subject/family filename')
            mean, candidate_times, metadata, status, reason, details = _read_subject(path, subject, spec)
            if status != 'done':
                excluded.append(dict(subject=subject, file=str(path), status=status, reason=reason))
                continue
            if reference is not None:
                differences = _metadata_differences(reference, metadata)
                if differences or any(not _equal(times[key], candidate_times[key]) for key in times):
                    raise ValueError('Cross-lock group metadata/axis mismatch: ' + ', '.join(differences or ['time axes']))
            else:
                reference, times = metadata, candidate_times
            means.append(mean)
            included.append(subject)
            provenance.append(details)
        except Exception as error:
            excluded.append(dict(subject=subject, file=str(path), status='error', reason=str(error)))
    if not selected:
        excluded.append(dict(subject='', file=str(input_root), status='missing', reason='No selected subjects or subject directories'))
    return dict(subjects=included, matrices=np.stack(means) if means else np.empty((0, 0, 0)),
                times=times or dict(train_times=np.array([]), test_times=np.array([])),
                metadata=reference, excluded=excluded, spec=dict(spec), provenance=provenance)


def build_paired_contrasts(specs):
    buckets = {}
    for spec in specs:
        _validate_spec(spec)
        if spec['family'] not in CONTRAST_RULES:
            continue
        # With hard = abs1 > 1 and confidence = abs1 >= subject w1,
        # w1 <= 1 makes hard trials all high confidence; w1 > 1 makes
        # easy trials all low confidence. Both bins can never each have
        # two classes within one subject, so their paired AUC contrast
        # is not estimable. Keep the individual bin conditions themselves.
        if spec['family'] == 'confidence_by_difficulty' and spec['target'] == 'w1':
            continue
        field, positive, negative = CONTRAST_RULES[spec['family']]
        if spec[field] not in (positive, negative):
            continue
        key = tuple(spec[name] for name in IDENTITY_KEYS if name not in ('condition', field))
        bucket = buckets.setdefault(key, {})
        if spec[field] in bucket:
            raise ValueError('Duplicate cross-lock semantic contrast arm')
        bucket[spec[field]] = spec
    contrasts = []
    for key, bucket in buckets.items():
        field, positive, negative = CONTRAST_RULES[key[0]]
        if positive in bucket and negative in bucket:
            left, right = bucket[positive], bucket[negative]
            description = dict(left, **{field: positive + '_minus_' + negative})
            condition = '{train_lock}_to_{test_lock}_{target}_{subset}_{session_set}'.format(**description)
            contrasts.append(dict(family=left['family'], condition=condition, positive=left, negative=right))
    return contrasts


def collect_contrast(positive, negative, condition):
    """Subtract matched arms only within the same lock direction and target."""
    family = positive['spec']['family']
    if family not in CONTRAST_RULES:
        raise ValueError('No predefined paired contrast for family ' + family)
    field, positive_name, negative_name = CONTRAST_RULES[family]
    if positive['spec'][field] != positive_name or negative['spec'][field] != negative_name:
        raise ValueError('Paired contrast arms disagree with the defined contrast direction')
    for key in tuple(key for key in IDENTITY_KEYS if key not in ('condition', field)) + ('scoring',):
        if positive['spec'][key] != negative['spec'][key]:
            raise ValueError('Paired cross-lock direction/target mismatch: ' + key)
    left_meta, right_meta = positive['metadata'], negative['metadata']
    if left_meta is not None and right_meta is not None:
        differences = _metadata_differences(left_meta, right_meta, paired=True)
        if differences or any(not _equal(positive['times'][key], negative['times'][key]) for key in positive['times']):
            raise ValueError('Incompatible paired cross-lock metadata/model/time axes: ' + ', '.join(differences or ['axes']))
    left = dict(zip(positive['subjects'], positive['matrices']))
    right = dict(zip(negative['subjects'], negative['matrices']))
    if len(left) != len(positive['subjects']) or len(right) != len(negative['subjects']):
        raise ValueError('Duplicate subjects in paired cross-lock contrast')
    common = sorted(set(left).intersection(right), key=_sort_subject)
    excluded = [dict(row, reason=arm + ' arm: ' + row['reason'])
                for arm, group in (('positive', positive), ('negative', negative)) for row in group['excluded']]
    already = {row['subject'] for row in excluded}
    excluded.extend(dict(subject=subject, file='', status='unpaired', reason='Subject lacks one valid cross-lock contrast arm')
                    for subject in sorted(set(left).symmetric_difference(right), key=_sort_subject) if subject not in already)
    left_provenance = {row['subject']: row for row in positive['provenance']}
    right_provenance = {row['subject']: row for row in negative['provenance']}
    included = []
    for subject in common:
        left_details, right_details = left_provenance.get(subject), right_provenance.get(subject)
        try:
            if left_details is None or right_details is None:
                raise ValueError('Missing paired-subject trial provenance')
            left_keys, right_keys = left_details['trial_keys'], right_details['trial_keys']
            if not left_keys or not right_keys:
                raise ValueError('Missing paired-subject trial keys')
            overlap = set(left_keys).intersection(right_keys)
            if overlap:
                raise ValueError('Paired contrast arms overlap %d trial key(s)' % len(overlap))
            if field == 'session_set' and 'eeg_sessions' in left_details and 'eeg_sessions' in right_details:
                overlap = set(left_details['eeg_sessions']).intersection(right_details['eeg_sessions'])
                if overlap:
                    raise ValueError('Paired early/late EEG session sets overlap: ' + ', '.join(sorted(overlap)))
            left_input, right_input = left_details.get('input_metadata', {}), right_details.get('input_metadata', {})
            if 'sub2_w1' in left_input or 'sub2_w1' in right_input:
                if 'sub2_w1' not in left_input or 'sub2_w1' not in right_input:
                    raise ValueError('Paired confidence threshold sub2_w1 is missing from one arm')
                left_w1, right_w1 = float(left_input['sub2_w1']), float(right_input['sub2_w1'])
                if not np.isfinite([left_w1, right_w1]).all() or left_w1 != right_w1:
                    raise ValueError('Paired actual confidence threshold sub2_w1 differs')
            included.append(subject)
        except (KeyError, TypeError, ValueError) as error:
            files = ';'.join(str(details.get('file', '')) for details in (left_details, right_details) if details is not None)
            excluded.append(dict(subject=subject, file=files, status='error', reason=str(error)))
    metadata = dict(left_meta or right_meta or {}, condition=condition, chance_level=0.,
                    contrast='positive-minus-negative', positive_condition=positive['spec']['condition'],
                    negative_condition=negative['spec']['condition'])
    provenance = [dict(subject=subject, positive=left_provenance[subject], negative=right_provenance[subject]) for subject in included]
    return dict(subjects=included,
                matrices=np.stack([left[subject] - right[subject] for subject in included]) if included else np.empty((0, 0, 0)),
                times=positive['times'] if left_meta is not None else negative['times'],
                metadata=metadata, excluded=excluded, spec=dict(positive['spec'], condition=condition, chance_level=0.),
                provenance=provenance)


def plot_matrix(mean, train_times, test_times, significant_mask, title, scoring='roc_auc',
                chance_level=.5, *, train_lock, test_lock):
    figure = _temporal.plot_matrix(mean, train_times, test_times, significant_mask,
                                  title, scoring=scoring, chance_level=chance_level)
    span = max(.05, float(np.max(np.abs(np.asarray(mean) - chance_level))))
    figure.axes[0].collections[0].set_norm(TwoSlopeNorm(
        vcenter=chance_level, vmin=chance_level - span, vmax=chance_level + span))
    figure.axes[0].set(xlabel='Testing time locked to %s (s)' % test_lock.upper(),
                       ylabel='Training time locked to %s (s)' % train_lock.upper())
    figure.axes[-1].set_ylabel('AUC difference' if scoring == 'roc_auc' and chance_level == 0.
                              else 'ROC AUC' if scoring == 'roc_auc' else 'R²')
    figure.tight_layout()
    return figure


def _save_analysis(group, output_root, figure_root, *, min_subjects, n_permutations,
                   n_jobs, alpha, cluster_forming_p, random_state, tail):
    spec = group['spec']
    directory = Path(output_root) / spec['family'] / 'cross_lock' / spec['condition']
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / (spec['condition'] + '_group_cross_generalization_' + CATEGORY + '.npz')
    figure_directory = Path(figure_root) / spec['family'] / 'cross_lock'
    figure_path = figure_directory / (spec['condition'] + '_' + CATEGORY + '.png')
    cells_path = directory / ('cells_' + CATEGORY + '.csv')
    cluster_path = directory / ('cluster_coordinates_' + CATEGORY + '.csv')
    atomic_save_npz(archive, dict(schema=GROUP_SCHEMA, category=CATEGORY, status='pending',
        condition=spec['condition'], family=spec['family'], train_lock=spec['train_lock'], test_lock=spec['test_lock'],
        target=spec['target'], subjects=np.asarray(group['subjects'], dtype=str),
        message='This cross-lock group analysis has started and has not completed'))
    # Invalidate only this new condition's previous display/statistical tables
    # before permutation, so an interrupted rerun cannot appear successful.
    for stale in (figure_path, cells_path, cluster_path):
        if stale.exists():
            stale.unlink()
    _write_csv(directory / ('subjects_' + CATEGORY + '.csv'), [dict(subject=subject) for subject in group['subjects']], ('subject',))
    _write_csv(directory / ('excluded_' + CATEGORY + '.csv'), group['excluded'], EXCLUSION_COLUMNS)
    n_subjects = len(group['subjects'])
    summary = dict(family=spec['family'], condition=spec['condition'], train_lock=spec['train_lock'], test_lock=spec['test_lock'],
                   target=spec['target'], n_subjects=n_subjects, n_excluded=len(group['excluded']),
                   n_errors=sum(row['status'] == 'error' for row in group['excluded']),
                   tail=tail, status='done', error='', reason='', n_clusters=0, n_significant_clusters=0)
    shape = group['matrices'].shape[1:]
    statistics = dict(t_obs=np.zeros(shape), clusters=[], cluster_p_values=np.array([]),
                      significant_mask=np.zeros(shape, dtype=bool), h0=np.array([]), threshold=np.nan)
    if group.get('analysis_error'):
        summary.update(status='error', error=group['analysis_error'])
    elif not n_subjects:
        if group['excluded'] and all(row['status'] == 'skipped' for row in group['excluded']):
            summary.update(status='not_estimable', reason='All subjects skipped: class/subset insufficient')
        else:
            summary['status'] = 'no_valid_data'
    elif n_subjects < min_subjects:
        summary['status'] = 'insufficient_subjects'
    else:
        try:
            statistics = run_cluster_test(group['matrices'], spec['chance_level'], tail=tail,
                n_permutations=n_permutations, alpha=alpha, cluster_forming_p=cluster_forming_p,
                random_state=random_state, n_jobs=n_jobs)
            summary.update(n_clusters=len(statistics['clusters']),
                           n_significant_clusters=int(np.sum(statistics['cluster_p_values'] < alpha)))
        except Exception as error:
            summary.update(status='error', error=str(error))
    mean = group['matrices'].mean(axis=0) if n_subjects else np.empty(shape)
    sem = group['matrices'].std(axis=0, ddof=1) / np.sqrt(n_subjects) if n_subjects > 1 else np.full(shape, np.nan)
    payload = dict(schema=GROUP_SCHEMA, category=CATEGORY, status=summary['status'], error=summary['error'], reason=summary['reason'],
        condition=spec['condition'], family=spec['family'], train_lock=spec['train_lock'], test_lock=spec['test_lock'],
        target=spec['target'], scoring=spec['scoring'], chance_level=spec['chance_level'], subjects=np.asarray(group['subjects'], dtype=str),
        subject_means=group['matrices'], scores_mean=mean, scores_sem=sem,
        metadata_json=_json(_plain(group['metadata'])), spec_json=_json(_plain(spec)),
        subject_provenance_json=np.asarray([_json(_plain(row)) for row in group['provenance']], dtype=str),
        excluded_json=_json(_plain(group['excluded'])), **group['times'],
        t_obs=statistics['t_obs'], significant_mask=statistics['significant_mask'],
        cluster_masks=np.stack(statistics['clusters']) if statistics['clusters'] else np.empty((0,) + shape, dtype=bool),
        cluster_p_values=statistics['cluster_p_values'], h0=statistics['h0'], threshold=statistics['threshold'],
        tail=tail, alpha=alpha, cluster_forming_p=cluster_forming_p,
        n_permutations=n_permutations, random_state=random_state,
        correction_scope='2D train-time by test-time grid within this one condition/contrast')
    cluster_rows = [dict(cluster_index=index, cluster_p=float(probability), significant=bool(probability < alpha),
                         train_index=int(train), test_index=int(test), train_time=float(group['times']['train_times'][train]),
                         test_time=float(group['times']['test_times'][test]), t_obs=float(statistics['t_obs'][train, test]))
                    for index, (mask, probability) in enumerate(zip(statistics['clusters'], statistics['cluster_p_values']))
                    for train, test in np.argwhere(mask)]
    _write_csv(cluster_path, cluster_rows,
        ('cluster_index', 'cluster_p', 'significant', 'train_index', 'test_index', 'train_time', 'test_time', 't_obs'))
    if n_subjects and summary['status'] != 'error':
        rows = [dict(train_index=int(train), test_index=int(test), train_time=float(group['times']['train_times'][train]),
                     test_time=float(group['times']['test_times'][test]), mean=float(mean[train, test]), sem=float(sem[train, test]),
                     t_obs=float(statistics['t_obs'][train, test]), significant=bool(statistics['significant_mask'][train, test]))
                for train, test in np.ndindex(shape)]
        _write_csv(cells_path, rows, ('train_index', 'test_index', 'train_time', 'test_time', 'mean', 'sem', 't_obs', 'significant'))
        figure_directory.mkdir(parents=True, exist_ok=True)
        title = '%s | Train %s -> Test %s | %s\n%s; n=%d subjects; %s' % (
            spec['family'], spec['train_lock'].upper(), spec['test_lock'].upper(), spec['target'],
            spec['condition'], n_subjects, summary['status'])
        figure = plot_matrix(mean, group['times']['train_times'], group['times']['test_times'], statistics['significant_mask'],
                             title, scoring=spec['scoring'], chance_level=spec['chance_level'],
                             train_lock=spec['train_lock'], test_lock=spec['test_lock'])
        figure.savefig(str(figure_path), dpi=180)
        plt.close(figure)
    else:
        # These paths are confined to this newly computed condition; an empty or
        # failed rerun must never retain a successful picture from a prior run.
        if cells_path.exists():
            cells_path.unlink()
        if figure_path.exists():
            figure_path.unlink()
    atomic_save_npz(archive, payload)
    return summary


def run_group(input_root=INPUT_ROOT, output_root=RESULT_ROOT, figure_root=FIGURE_ROOT,
              specs=None, families=None, subjects=None, n_permutations=None, min_subjects=3,
              n_jobs=1, alpha=.05, cluster_forming_p=.05, random_state=12345, paired=True,
              summary_name=None, train_locks=None, test_locks=None, targets=None):
    n_permutations = getattr(CS, 'DEFAULT_N_PERMUTATIONS', 1000) if n_permutations is None else n_permutations
    _validate_stat_options(n_permutations, n_jobs, random_state, min_subjects)
    if not 0 < alpha < 1 or not 0 < cluster_forming_p < 1:
        raise ValueError('Invalid group alpha or cluster-forming probability')
    if summary_name is not None and re.fullmatch(r'[A-Za-z0-9_]+', summary_name) is None:
        raise ValueError('Invalid cross-lock group summary name')
    if specs is None:
        from cross_generalization_inputs import condition_catalog
        specs = condition_catalog(families, train_locks=train_locks, test_locks=test_locks, targets=targets)
    specs = list(specs)
    for specification in specs:
        _validate_spec(specification)
    if len({(item['family'], item['condition']) for item in specs}) != len(specs):
        raise ValueError('Duplicate cross-lock condition identities')
    input_root = Path(input_root)
    selected = _subject_names(input_root, subjects)
    index = _inventory(input_root)
    groups, summaries = {}, []
    options = dict(min_subjects=min_subjects, n_permutations=n_permutations, n_jobs=n_jobs,
                   alpha=alpha, cluster_forming_p=cluster_forming_p, random_state=random_state)
    for specification in specs:
        group = collect_condition(input_root, specification, subjects=selected, _index=index)
        groups[(specification['family'], specification['condition'])] = group
        summaries.append(_save_analysis(group, output_root, figure_root, tail=1, **options))
    if paired:
        for contrast in build_paired_contrasts(specs):
            positive = groups[(contrast['family'], contrast['positive']['condition'])]
            negative = groups[(contrast['family'], contrast['negative']['condition'])]
            try:
                group = collect_contrast(positive, negative, contrast['condition'])
            except Exception as error:
                group = dict(positive, subjects=[], matrices=np.empty((0, 0, 0)), provenance=[],
                             spec=dict(positive['spec'], condition=contrast['condition'], chance_level=0.),
                             metadata=dict(positive['metadata'] or {}, condition=contrast['condition'], chance_level=0.),
                             analysis_error=str(error), excluded=positive['excluded'] + negative['excluded'] +
                             [dict(subject='', file='', status='error', reason=str(error))])
            summaries.append(_save_analysis(group, output_root, figure_root, tail=0, **options))
    Path(output_root).mkdir(parents=True, exist_ok=True)
    stem = 'summary_cross_lock' + ('_' + summary_name if summary_name else '')
    _write_csv(Path(output_root) / (stem + '_' + CATEGORY + '.csv'), summaries,
        ('family', 'condition', 'train_lock', 'test_lock', 'target', 'status', 'n_subjects', 'n_excluded', 'n_errors',
         'tail', 'n_clusters', 'n_significant_clusters', 'error', 'reason'))
    failed = not summaries or any(row['status'] in ('error', 'no_valid_data') or row['n_errors'] for row in summaries)
    return dict(summary=summaries, exit_code=int(failed))


def build_arg_parser(default_families=None, allowed_families=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=INPUT_ROOT)
    parser.add_argument('--output-root', type=Path, default=RESULT_ROOT)
    parser.add_argument('--figure-root', type=Path, default=FIGURE_ROOT)
    parser.add_argument('--families', nargs='+', choices=allowed_families, default=default_families)
    parser.add_argument('--subjects', nargs='+')
    parser.add_argument('--train-lock', '--train-locks', dest='train_locks', nargs='+', choices=('s1', 'r1', 's2'))
    parser.add_argument('--test-lock', '--test-locks', dest='test_locks', nargs='+', choices=('s1', 'r1', 's2'))
    parser.add_argument('--decode-types', '--gen-decode-types', '--targets', dest='targets', nargs='+')
    parser.add_argument('--n-permutations', type=int, default=getattr(CS, 'DEFAULT_N_PERMUTATIONS', 1000))
    parser.add_argument('--min-subjects', type=int, default=3)
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--random-state', type=int, default=getattr(CS, 'DEFAULT_RANDOM_STATE', 12345))
    parser.add_argument('--alpha', type=float, default=.05)
    parser.add_argument('--cluster-forming-p', type=float, default=.05)
    parser.add_argument('--no-paired', action='store_true')
    parser.add_argument('--list-conditions', action='store_true')
    return parser


def main(argv=None, *, default_families=None, allowed_families=None, summary_name=None):
    args = build_arg_parser(default_families, allowed_families).parse_args(argv)
    from cross_generalization_inputs import condition_catalog
    specs = condition_catalog(args.families, train_locks=args.train_locks, test_locks=args.test_locks, targets=args.targets)
    if args.list_conditions:
        for specification in specs:
            print('%s/%s' % (specification['family'], specification['condition']))
        return 0
    result = run_group(args.input_root, args.output_root, args.figure_root, specs=specs, families=args.families,
        subjects=args.subjects, n_permutations=args.n_permutations, min_subjects=args.min_subjects,
        n_jobs=args.n_jobs, alpha=args.alpha, cluster_forming_p=args.cluster_forming_p,
        random_state=args.random_state, paired=not args.no_paired, summary_name=summary_name)
    for row in result['summary']:
        print('[%s] %s/%s: n=%d subjects' % (row['status'], row['family'], row['condition'], row['n_subjects']))
    return result['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
