"""Paired cross-lock ROC-AUC; each target uses the same label at both locks."""
from pathlib import Path
import re
from time import perf_counter

import mne
import numpy as np
import pandas as pd
from mne.decoding import GeneralizingEstimator
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common_settings as CS
import utils

CATEGORY = 'nondiscrete'
LOCKS = ('s1', 'r1', 's2')
FORWARD_PAIRS = (('s1', 'r1'), ('s1', 's2'), ('r1', 's2'))
TARGETS = ('acc1', 'acc2', 'w1')
SCHEMA = 'paired-cross-lock-v2'


def normalize_choices(value, allowed, name):
    values = (value,) if isinstance(value, str) else tuple(value)
    if not values or len(set(values)) != len(values) or any(v not in allowed for v in values):
        raise ValueError(f'{name}: select unique values from {allowed}, got {values}')
    return values


def iter_conditions(train_locks=LOCKS, test_locks=LOCKS, decode_types=TARGETS):
    train = normalize_choices(train_locks, LOCKS, 'train_lock')
    test = normalize_choices(test_locks, LOCKS, 'test_lock')
    targets = normalize_choices(decode_types, TARGETS, 'decode_type')
    jobs = [(left, right, target) for left in train for right in test
            if (left, right) in FORWARD_PAIRS for target in targets]
    if not jobs:
        raise ValueError('Select a forward pair: s1→r1, s1→s2, or r1→s2')
    return jobs


def condition_name(train_lock, test_lock, decode_type):
    iter_conditions((train_lock,), (test_lock,), (decode_type,))
    return f'{train_lock}_to_{test_lock}_{decode_type}_generalization'


def result_filename(subject, train_lock, test_lock, decode_type, session_set='all'):
    period = '' if session_set == 'all' else '_' + session_set
    return f'{subject}_{condition_name(train_lock, test_lock, decode_type)}{period}_scores_{CATEGORY}.npz'


def add_selection_arguments(parser, train_locks=LOCKS, test_locks=LOCKS, decode_types=TARGETS):
    parser.add_argument('--train-lock', nargs='+', choices=LOCKS, default=train_locks)
    parser.add_argument('--test-lock', nargs='+', choices=LOCKS, default=test_locks)
    parser.add_argument('--gen-decode-types', nargs='+', choices=TARGETS, default=decode_types,
                        help='Each target uses the same labels for training and testing; w1 is high/low confidence.')


def load_subject(subject, train_lock, test_lock, decode_types=TARGETS, session_set='all',
                 eeg_root=None, behavior_path=None, fit_par_path=None):
    iter_conditions((train_lock,), (test_lock,), decode_types)
    if not re.fullmatch(r'sub\d+', subject) or session_set not in ('all', 'early', 'late'):
        raise ValueError('Invalid subject or session_set')
    sid = int(subject[3:])
    frame = utils.read_behavior(behavior_path or Path(CS.BEHAVIOR_DIR) / CS.BEHAVIOR_FILENAME)
    sessions = utils.get_behavior_sessions_for_subject(frame, sid)
    eeg_sessions = utils.behavior_sessions_to_eeg_sessions(sessions)
    if len(set(eeg_sessions)) != len(eeg_sessions):
        raise utils.TrialAlignmentError('Multiple behavior recordings map to one EEG session')
    allowed = None if session_set == 'all' else ((1, 2) if session_set == 'early' else (3, 4))
    selected = [(s, e) for s, e in zip(sessions, eeg_sessions)
                if allowed is None or int(e[4:]) in allowed]
    if not selected or (allowed is not None and {int(e[4:]) for _, e in selected} != set(allowed)):
        raise utils.TrialAlignmentError(f'{subject}: missing sessions for {session_set}')
    sessions, eeg_sessions = map(list, zip(*selected))
    behavior = utils.get_behavior_blocks_by_sessions(frame, sid, sessions)
    blocks = {eeg: behavior.loc[behavior.id_sess.astype(str) == str(sess)].copy()
              for sess, eeg in selected}
    root = Path(eeg_root or CS.CLEAN_EEG_ROOT) / subject
    indexed = {}
    for lock in (train_lock, test_lock):
        candidates = list(root.glob(CS.LOCK_CONFIGS[lock]['epoch_pattern']))
        indexed[lock] = {}
        for session in eeg_sessions:
            matches = [p for p in candidates if utils.file_has_exact_session(str(p), session)]
            if len(matches) != 1:
                raise utils.TrialAlignmentError(f'{subject} {session} {lock}: expected one file, got {len(matches)}')
            indexed[lock][session] = matches[0]
    left, right, aligned = utils.read_generalization_pairs(
        indexed[train_lock], indexed[test_lock], blocks, train_lock, test_lock)
    w1 = None
    if 'w1' in decode_types:
        fit = utils.read_fit_par(fit_par_path or Path(CS.BEHAVIOR_DIR) / CS.FIT_PAR_FILENAME)
        w1 = utils.get_subject_w1(fit, sid, model=CS.FIT_PAR_MODEL)
    return dict(subject=subject, train_lock=train_lock, test_lock=test_lock,
                train_epochs=left, test_epochs=right, beh_aligned=aligned, w1=w1,
                behavior_sessions=sessions, keep_sessions=eeg_sessions)


def _metadata(data, target, session_set, n_splits, test_size, random_state, estimator_kind):
    left, right = data['train_epochs'], data['test_epochs']
    metadata = dict(generalization_schema=SCHEMA, data_category=CATEGORY,
                    preprocessing_schema=CS.PREPROCESSING_SCHEMA,
                    alignment_method='v2_trial_id_behavior_row_order',
                    subject=data['subject'], session_set=session_set,
                    train_lock=data['train_lock'], test_lock=data['test_lock'], decode_type=target,
                    label_definition='abs1 >= sub2.w1' if target == 'w1' else target,
                    trial_filter='all_aligned_trials', fit_par_model=CS.FIT_PAR_MODEL,
                    cv_description='paired_StratifiedShuffleSplit_disjoint_trial_indices',
                    n_splits=n_splits, test_size=test_size, random_state=random_state,
                    estimator_kind=estimator_kind, ch_names=np.asarray(left.ch_names),
                    times_train=left.times.copy(), times_test=right.times.copy(),
                    behavior_sessions=np.asarray(data['behavior_sessions'], dtype=str),
                    eeg_sessions=np.asarray(data['keep_sessions'], dtype=str))
    for prefix, lock, ep in (('train', data['train_lock'], left), ('test', data['test_lock'], right)):
        config = CS.LOCK_CONFIGS[lock]
        metadata[prefix + '_baseline'] = np.asarray(config['baseline'], dtype=float)
        metadata[prefix + '_crop'] = np.asarray(config['crop'], dtype=float)
        metadata[prefix + '_actual_window'] = ep.times[[0, -1]]
        metadata[prefix + '_resample_hz'] = float(ep.info['sfreq'])
    return metadata


def run_condition(data, decode_type, result_root, figure_root, session_set='all',
                  n_splits=100, test_size=.2, random_state=12345, n_jobs=1,
                  estimator_kind='nested_l1'):
    """Save one pair/target, including explicit failed/skipped diagnostics."""
    if session_set not in ('all', 'early', 'late') or estimator_kind not in ('nested_l1', 'fixed_l2'):
        raise ValueError('Invalid session_set or estimator_kind')
    if n_splits < 1 or n_jobs < 1 or not 0 < test_size < 1:
        raise ValueError('Invalid CV configuration')
    train, test, subject = data['train_lock'], data['test_lock'], data['subject']
    stem = condition_name(train, test, decode_type)
    folder = Path(result_root) / subject
    figures = Path(figure_root) / subject
    if session_set != 'all':
        folder, figures = folder / session_set, figures / session_set
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / result_filename(subject, train, test, decode_type, session_set)
    payload = _metadata(data, decode_type, session_set, n_splits, test_size, random_state, estimator_kind)
    left, right = data['train_epochs'], data['test_epochs']
    condition_start = perf_counter()
    progress_name = f'{subject} {train}->{test} {decode_type} {session_set}'
    print(f'[GEN START] {progress_name}; trials={len(left)}, channels={len(left.ch_names)}, '
          f'train_times={len(left.times)}, test_times={len(right.times)}, '
          f'splits={n_splits}, estimator={estimator_kind}, n_jobs={n_jobs}', flush=True)
    status, message = 'done', ''
    try:
        if left.ch_names != right.ch_names or left.get_channel_types() != right.get_channel_types():
            raise utils.TrialAlignmentError('Train/test channel names/order/types differ')
        if (len(left) != len(right) or len(left) != len(data['beh_aligned'])
                or left.metadata is None or right.metadata is None
                or left.metadata.trial_key.astype(str).tolist() != right.metadata.trial_key.astype(str).tolist()
                or left.metadata.trial_key.duplicated().any()):
            raise utils.TrialAlignmentError('Train/test trial keys/counts differ or are duplicated')
        for ep, lock in ((left, train), (right, test)):
            if 'lock' in ep.metadata and not ep.metadata['lock'].eq(lock).all():
                raise utils.TrialAlignmentError('Wrong saved lock metadata')
        behavior = data['beh_aligned']
        if decode_type == 'w1':
            if data.get('confidence_error'):
                raise ValueError(data['confidence_error'])
            if data['w1'] is None or not np.isfinite(float(data['w1'])):
                raise ValueError('w1 requires a finite fitted sub2.w1')
            labels, _ = utils.make_confidence_label(behavior, data['w1'], abs_col='abs1')
            payload['sub2_w1'] = float(data['w1'])
        else:
            labels = utils.get_behavior_accuracy_label(behavior, decode_type, decode_type)
        labels = np.asarray(labels, dtype=int)
        payload['labels'] = labels
        if len(np.unique(labels)) < 2:
            status, message = 'skipped', f'{decode_type}: label has only one class'
        else:
            X_left, X_right = left.get_data(copy=False), right.get_data(copy=False)
            if not np.isfinite(X_left).all() or not np.isfinite(X_right).all():
                raise ValueError('EEG samples contain NaN/inf')
            cv = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=random_state)
            splits = list(cv.split(X_left, labels))
            scores = []
            for split_number, (train_idx, test_idx) in enumerate(splits, start=1):
                if len(np.intersect1d(train_idx, test_idx)):
                    raise ValueError('Train/test trials overlap')
                if estimator_kind == 'nested_l1':
                    classifier = LogisticRegressionCV(
                        solver='liblinear', class_weight='balanced', penalty='l1',
                        Cs=np.logspace(-3, 3, 7), cv=5, scoring='roc_auc',
                        max_iter=3000, random_state=random_state, n_jobs=1)
                else:
                    classifier = LogisticRegression(solver='liblinear', class_weight='balanced',
                                                    max_iter=1000, random_state=random_state)
                model = GeneralizingEstimator(make_pipeline(StandardScaler(), classifier),
                                              scoring='roc_auc', n_jobs=n_jobs, verbose=True)
                split_start = perf_counter()
                print(f'[CV {split_number}/{n_splits}] {progress_name}: FIT; '
                      f'train_trials={len(train_idx)}, test_trials={len(test_idx)}', flush=True)
                model.fit(X_left[train_idx], labels[train_idx])
                print(f'[CV {split_number}/{n_splits}] {progress_name}: SCORE; '
                      f'fit_seconds={perf_counter() - split_start:.1f}', flush=True)
                matrix = np.asarray(model.score(X_right[test_idx], labels[test_idx]))
                utils.validate_generalization_matrix(matrix, left.times, right.times)
                scores.append(matrix)
                elapsed = perf_counter() - condition_start
                remaining = elapsed / split_number * (n_splits - split_number)
                print(f'[CV {split_number}/{n_splits}] {progress_name}: DONE; '
                      f'split_seconds={perf_counter() - split_start:.1f}, '
                      f'elapsed_seconds={elapsed:.1f}, estimated_remaining_seconds={remaining:.1f}',
                      flush=True)
            raw = np.stack(scores)
            payload.update(scores_raw=raw, scores_mean=raw.mean(axis=0),
                           scores_sem=raw.std(axis=0, ddof=1) / np.sqrt(n_splits) if n_splits > 1 else np.zeros_like(raw[0]),
                           cv_train_indices=np.stack([a for a, _ in splits]),
                           cv_test_indices=np.stack([b for _, b in splits]),
                           trial_keys=left.metadata.trial_key.astype(str).to_numpy(dtype=str))
            period = '' if session_set == 'all' else '_' + session_set
            prefix = f'{subject}_{stem}{period}'
            used = behavior.copy()
            used['generalization_label'] = labels
            used.to_csv(folder / f'{prefix}_behavior_{CATEGORY}.csv', index=False)
            figures.mkdir(parents=True, exist_ok=True)
            plot_matrix(raw.mean(axis=0), left.times, right.times, train, test,
                        f'{subject} {train} → {test}: {decode_type} ({session_set})',
                        figures / f'{prefix}_{CATEGORY}.png')
    except Exception as error:
        status, message = 'error', repr(error)
    payload.update(status=status, message=message)
    np.savez_compressed(path, **payload)
    print(f'[{status.upper()}] {path}: {message}; '
          f'total_seconds={perf_counter() - condition_start:.1f}', flush=True)
    return path


def plot_matrix(matrix, train_times, test_times, train_lock, test_lock, title, path):
    fig, ax = utils.plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, origin='lower', aspect='auto', cmap='RdBu_r', vmin=.4, vmax=.6,
                   extent=[test_times[0], test_times[-1], train_times[0], train_times[-1]])
    ax.axhline(0, color='k', linewidth=1)
    ax.axvline(0, color='k', linewidth=1)
    ax.set_xlabel(f'Test time, {test_lock} (s)')
    ax.set_ylabel(f'Train time, {train_lock} (s)')
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label='AUC')
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    utils.plt.close(fig)


def run_targets(data, decode_types, result_root, figure_root, **settings):
    targets = normalize_choices(decode_types, TARGETS, 'decode_type')
    outputs = [run_condition(data, target, result_root, figure_root, **settings) for target in targets]
    errors = []
    for path in outputs:
        with np.load(path, allow_pickle=False) as bundle:
            if bundle['status'].item() == 'error':
                errors.append(f'{path.name}: {bundle["message"].item()}')
    if errors:
        raise RuntimeError('Generalization errors (other targets were attempted): ' + '; '.join(errors))
    return outputs


def run_selection(subject, train_locks, test_locks, decode_types, result_root, figure_root,
                  session_set='all', eeg_root=None, behavior_path=None, fit_par_path=None, **settings):
    jobs = iter_conditions(train_locks, test_locks, decode_types)
    outputs, errors = [], []
    for train, test in dict.fromkeys((a, b) for a, b, _ in jobs):
        print(f'[LOAD] {subject} {train}->{test}; session_set={session_set}; '
              f'targets={",".join(decode_types)}', flush=True)
        try:
            # Fitted confidence inputs must not block either accuracy target.
            accuracy_targets = tuple(t for t in decode_types if t != 'w1') or ('acc1',)
            data = load_subject(subject, train, test, accuracy_targets, session_set,
                                eeg_root, behavior_path, fit_par_path)
        except Exception as error:
            for target in decode_types:
                outputs.append(save_load_error(subject, train, test, target, session_set, result_root, error))
            errors.append(f'{train} → {test}: {error}')
            print(f'[ERROR] {errors[-1]}')
            continue
        if 'w1' in decode_types:
            try:
                fit = utils.read_fit_par(fit_par_path or Path(CS.BEHAVIOR_DIR) / CS.FIT_PAR_FILENAME)
                data['w1'] = utils.get_subject_w1(fit, int(subject[3:]), model=CS.FIT_PAR_MODEL)
            except Exception as error:
                data['w1'] = None
                data['confidence_error'] = repr(error)
        try:
            outputs.extend(run_targets(data, decode_types, result_root, figure_root,
                                       session_set=session_set, **settings))
        except Exception as error:
            errors.append(f'{train} → {test}: {error}')
            print(f'[ERROR] {errors[-1]}')
    if errors:
        raise RuntimeError('Generalization failed for: ' + '; '.join(errors))
    return outputs


def save_load_error(subject, train_lock, test_lock, target, session_set, result_root, error):
    folder = Path(result_root) / subject
    if session_set != 'all':
        folder = folder / session_set
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / result_filename(subject, train_lock, test_lock, target, session_set)
    np.savez_compressed(path, subject=subject, train_lock=train_lock, test_lock=test_lock,
                        decode_type=target, session_set=session_set, data_category=CATEGORY,
                        generalization_schema=SCHEMA, status='error', message=repr(error))
    return path


def validate_result(bundle, subject, train_lock, test_lock, decode_type, session_set='all', *,
                    allow_auc_polarity_compat=False):
    """Validate a producer result; only pure ROC-AUC readers may opt into old w1 coding.

    The opt-in recognizes the same unordered partition without changing labels,
    scores, or the provenance of the original model fit.
    """
    status = utils._npz_scalar_text(bundle, 'status')
    if status != 'done':
        message = utils._npz_scalar_text(bundle, 'message') if 'message' in bundle else ''
        raise ValueError(f'Generalization status={status}: {message}')
    expected = dict(generalization_schema=SCHEMA, data_category=CATEGORY,
                    preprocessing_schema=CS.PREPROCESSING_SCHEMA, subject=subject,
                    train_lock=train_lock, test_lock=test_lock, decode_type=decode_type,
                    session_set=session_set, status='done', trial_filter='all_aligned_trials',
                    alignment_method='v2_trial_id_behavior_row_order',
                    label_definition='abs1 >= sub2.w1' if decode_type == 'w1' else decode_type,
                    cv_description='paired_StratifiedShuffleSplit_disjoint_trial_indices')
    if decode_type == 'w1':
        rule = utils._npz_scalar_text(bundle, 'label_definition')
        polarity = utils.confidence_rule_polarity(rule)
        partition = utils.confidence_auc_partition_rule(rule)
        thresholds = []
        for key in ('label_definition', 'confidence_rule', 'label_confidence'):
            if key not in bundle:
                continue
            source_rule = utils._npz_scalar_text(bundle, key)
            if (utils.confidence_rule_polarity(source_rule) != polarity
                    or utils.confidence_auc_partition_rule(source_rule) != partition):
                raise ValueError('Conflicting confidence label rules')
            normalized_rule = re.sub(r'\s+', '', source_rule).lower()
            suffix = re.search(r'\(w1=([^()]*)\)$', normalized_rule)
            if suffix is not None:
                thresholds.append(float(suffix.group(1)))
        if ('confidence_polarity' in bundle
                and utils._npz_scalar_text(bundle, 'confidence_polarity') != polarity):
            raise ValueError('Conflicting confidence polarity metadata')
        if 'sub2_w1' in bundle:
            threshold = np.asarray(bundle['sub2_w1'], dtype=float)
            if threshold.size != 1 or not np.isfinite(threshold).all():
                raise ValueError('Confidence sub2_w1 must be one finite threshold')
            thresholds.append(float(threshold.reshape(-1)[0]))
        if thresholds and any(value != thresholds[0] for value in thresholds):
            raise ValueError('Conflicting confidence w1 thresholds')
        if allow_auc_polarity_compat:
            del expected['label_definition']
    for key, value in expected.items():
        if utils._npz_scalar_text(bundle, key) != value:
            raise ValueError(f'{key} metadata differs from requested {value}')
    keys = ('estimator_kind', 'ch_names', 'n_splits', 'test_size', 'random_state',
            'train_baseline', 'test_baseline', 'train_crop', 'test_crop',
            'train_actual_window', 'test_actual_window', 'train_resample_hz', 'test_resample_hz',
            'fit_par_model', 'times_train', 'times_test')
    missing = [key for key in (*keys, 'scores_raw', 'scores_mean', 'cv_train_indices', 'cv_test_indices',
                               'trial_keys', 'labels') if key not in bundle]
    if missing:
        raise ValueError(f'Missing generalization metadata/results: {missing}')
    matrix = np.asarray(bundle['scores_mean'], dtype=float)
    utils.validate_generalization_matrix(matrix, bundle['times_train'], bundle['times_test'])
    raw = np.asarray(bundle['scores_raw'], dtype=float)
    if (raw.shape != (int(bundle['n_splits']), *matrix.shape) or not np.isfinite(raw).all()
            or np.any((raw < 0) | (raw > 1))):
        raise ValueError('Invalid CV scores shape/values')
    if not np.allclose(raw.mean(axis=0), matrix):
        raise ValueError('Mean matrix differs from CV scores')
    left, right = np.asarray(bundle['cv_train_indices']), np.asarray(bundle['cv_test_indices'])
    n_trials = len(bundle['trial_keys'])
    labels = np.asarray(bundle['labels'])
    if (left.ndim != 2 or right.ndim != 2 or len(left) != len(raw) or len(right) != len(raw)
            or len(np.unique(bundle['trial_keys'])) != n_trials or len(labels) != n_trials):
        raise ValueError('Invalid CV provenance')
    if decode_type == 'w1' and allow_auc_polarity_compat:
        if (labels.ndim != 1 or not np.issubdtype(labels.dtype, np.number)
                or not np.isfinite(labels).all() or not np.isin(labels, (0, 1)).all()):
            raise ValueError('Confidence ROC-AUC requires finite one-dimensional binary labels')
    for a, b in zip(left, right):
        if (not np.issubdtype(a.dtype, np.integer) or not np.issubdtype(b.dtype, np.integer)
                or len(np.intersect1d(a, b)) or min(a.min(), b.min()) < 0
                or max(a.max(), b.max()) >= n_trials or len(np.unique(a)) != len(a)
                or len(np.unique(b)) != len(b) or len(a) + len(b) != n_trials):
            raise ValueError('Invalid/overlapping held-out trial indices')
        if (decode_type == 'w1' and allow_auc_polarity_compat
                and (len(np.unique(labels[a])) != 2 or len(np.unique(labels[b])) != 2)):
            raise ValueError('Confidence ROC-AUC requires both classes in each train/test partition')
    metadata = {key: np.asarray(bundle[key]).copy() for key in keys}
    if decode_type == 'w1' and allow_auc_polarity_compat:
        metadata['confidence_auc_partition'] = partition
    return metadata


def load_group(input_root, train_lock, test_lock, decode_type, session_set='all', exclude_subjects=()):
    root = Path(input_root)
    files = []
    for folder in sorted(root.glob('sub*')):
        if re.fullmatch(r'sub\d+', folder.name) and folder.name not in exclude_subjects:
            location = folder if session_set == 'all' else folder / session_set
            files.append((folder.name, location / result_filename(folder.name, train_lock, test_lock,
                                                                  decode_type, session_set)))
    subjects, matrices, skipped, metadata_warnings = [], [], [], []
    source_rules, source_polarities, source_files = [], [], []
    reference = None
    for subject, path in files:
        try:
            with np.load(path, allow_pickle=False) as bundle:
                metadata = validate_result(bundle, subject, train_lock, test_lock, decode_type, session_set,
                                           allow_auc_polarity_compat=True)
                if reference is not None and not utils.matching_metadata(reference, metadata):
                    raise ValueError('Generalization configuration/times differ from group reference')
                matrix = np.asarray(bundle['scores_mean'], dtype=float).copy()
                if decode_type == 'w1':
                    source_rule = utils._npz_scalar_text(bundle, 'label_definition')
                    source_polarity = utils.confidence_rule_polarity(source_rule)
            reference = metadata
            subjects.append(subject)
            matrices.append(matrix)
            if decode_type == 'w1':
                source_rules.append(source_rule)
                source_polarities.append(source_polarity)
                source_files.append(str(path))
                if source_polarity == 'legacy_low_lt':
                    metadata_warnings.append(dict(
                        subject=subject, file=str(path),
                        reason=f'Legacy low-positive fit retained for pure ROC-AUC; source rule: {source_rule}'))
        except Exception as error:
            skipped.append(dict(subject=subject, file=str(path), path=str(path),
                                session_set=session_set, reason=repr(error)))
    identity = dict(train_lock=train_lock, test_lock=test_lock, decode_type=decode_type,
                    data_category=CATEGORY, generalization_schema=SCHEMA,
                    preprocessing_schema=CS.PREPROCESSING_SCHEMA,
                    label_definition=(utils.confidence_auc_partition_rule('abs1 >= sub2.w1')
                                      if decode_type == 'w1' else decode_type),
                    alignment_method='v2_trial_id_behavior_row_order',
                    cv_description='paired_StratifiedShuffleSplit_disjoint_trial_indices')
    if decode_type == 'w1':
        identity.update(confidence_auc_partition=identity['label_definition'],
                        source_confidence_rules=np.asarray(source_rules, dtype=str),
                        source_confidence_polarities=np.asarray(source_polarities, dtype=str),
                        source_confidence_files=np.asarray(source_files, dtype=str))
    if reference is not None:
        for key, value in reference.items():
            if key not in ('times_train', 'times_test'):
                identity['cv_' + key if key in ('random_state', 'n_splits', 'test_size') else key] = value
    return dict(subjects=subjects, data=np.stack(matrices) if matrices else np.empty((0, 0, 0)),
                times_train=None if reference is None else reference['times_train'],
                times_test=None if reference is None else reference['times_test'],
                skipped=skipped, metadata_warnings=metadata_warnings, generalization_metadata=identity)
