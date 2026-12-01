"""Within-subject dot R1 -> line S2 and line R1 -> dot S2 generalization.

R1/S2 are paired by original trial identity before stratified 80/20 splitting.
Only held-out trials are tested. Directional AUC matrices remain separate;
only CV repeats are averaged within a direction. No validation set or tuning.
Keep the full R1 [-500,300) ms by S2 [-420,300) ms matrix; no exclusion
or mask is applied for physical-time overlap between event-locked windows.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from mne.decoding import GeneralizingEstimator
from sklearn.model_selection import StratifiedShuffleSplit


def _load_helper():
    path = Path(__file__).resolve().parent / '38.0.single_subject_dot_line_cross_decoding.py'
    spec = importlib.util.spec_from_file_location('_r1_s2_dot_line_helper', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


helper = _load_helper()
InsufficientTrials = helper.InsufficientTrials
CATEGORY = 'discrete'
SCHEMA = 'r1-s2-dot-line-directional-full-window-v3'
CONDITION = 'r1_to_s2_w1_dot_line_generalization'
DIRECTIONS = ('dot_to_line', 'line_to_dot')
TRAIN_WINDOW = (-.5, .3)
TEST_WINDOW = (-.42, .3)

# Edit these defaults or use 48.1 to create one Python/shell pair per subject.
sub = 'sub18'
n_jobs = 4
n_splits = 100
test_size = .2
random_state = 12345
c_value = 1.0
max_iter = 3000
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def archive_name(subject):
    return subject + '_' + CONDITION + '_scores_discrete.npz'


def status_name(subject):
    return subject + '_' + CONDITION + '_status_discrete.json'


def confidence_labels(abs1, w1):
    values = np.asarray(abs1, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or not np.isfinite(w1):
        raise ValueError('abs1 and individual w1 must be finite')
    return (values >= w1).astype(int)


def window_indices(times, window):
    """Require the complete 100 Hz grid, with the upper bound excluded."""
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Invalid time axis')
    start, stop = window
    indices = np.flatnonzero((times >= start - 1e-9) & (times < stop - 1e-9))
    expected = np.arange(round(start * 100), round(stop * 100)) / 100.
    if len(indices) != len(expected) or not np.allclose(times[indices], expected, rtol=0, atol=1e-8):
        raise ValueError('Epochs must cover the complete requested 100 Hz window: ' + str(window))
    return indices


def pair_inputs(left, right, subject):
    """Intersect ICA survivors and check behavior/markers without truncating rows."""
    a, b = left['epochs'], right['epochs']
    domains_a = helper.classify_domains(a, left['beh_aligned'], subject, 'r1')
    domains_b = helper.classify_domains(b, right['beh_aligned'], subject, 's2')
    if (a.ch_names != b.ch_names or a.get_channel_types() != b.get_channel_types()
            or not np.array_equal(left['keep_sessions'], right['keep_sessions'])
            or not np.array_equal(left['behavior_sessions'], right['behavior_sessions'])):
        raise ValueError('R1/S2 channel or session selections differ')
    positions_a = np.asarray([channel['loc'][:3] for channel in a.info['chs']])
    positions_b = np.asarray([channel['loc'][:3] for channel in b.info['chs']])
    if not np.allclose(positions_a, positions_b, rtol=0, atol=1e-10, equal_nan=True):
        raise ValueError('R1/S2 channel positions differ')
    if not np.isfinite(left['w1']) or left['w1'] != right['w1']:
        raise ValueError('R1/S2 fitted w1 thresholds differ')
    keys_a = a.metadata['trial_key'].to_numpy(dtype=str)
    keys_b = b.metadata['trial_key'].to_numpy(dtype=str)
    lookup = {key: index for index, key in enumerate(keys_b)}
    ia = np.asarray([i for i, key in enumerate(keys_a) if key in lookup], dtype=int)
    if not len(ia):
        raise InsufficientTrials('No common R1/S2 trial keys')
    ib = np.asarray([lookup[keys_a[i]] for i in ia], dtype=int)
    ba = left['beh_aligned'].iloc[ia].reset_index(drop=True)
    bb = right['beh_aligned'].iloc[ib].reset_index(drop=True)
    if set(ba.columns) != set(bb.columns):
        raise ValueError('R1/S2 behavior schemas differ')
    for column in ba.columns:
        if column not in ('_epoch_selection', '_epoch_index'):
            if not (ba[column].eq(bb[column]) | (ba[column].isna() & bb[column].isna())).all():
                raise ValueError('R1/S2 common-trial behavior differs: ' + column)
    for column in ('subject', 'session', 'trial_id', 'trial_key', 'recording', 's1_code', 's2_code'):
        if column not in a.metadata or column not in b.metadata:
            raise ValueError('Missing cross-lock provenance: ' + column)
        va = a.metadata.iloc[ia][column].reset_index(drop=True)
        vb = b.metadata.iloc[ib][column].reset_index(drop=True)
        if not va.eq(vb).all():
            raise ValueError('R1/S2 common-trial metadata differs: ' + column)
    if np.any(domains_a[ia] == domains_b[ib]):
        raise ValueError('R1/S2 task domains must be opposite on every paired trial')
    ti = window_indices(a.times, TRAIN_WINDOW)
    tj = window_indices(b.times, TEST_WINDOW)
    abs1 = pd.to_numeric(ba['abs1'], errors='raise').to_numpy(dtype=float)
    shared = set(keys_a[ia])
    audit = pd.concat([
        pd.DataFrame(dict(lock=lock, original_index=np.arange(len(keys)), trial_key=keys,
                          disposition=['paired' if key in shared else 'missing_other_lock' for key in keys]))
        for lock, keys in (('r1', keys_a), ('s2', keys_b))], ignore_index=True)
    return dict(X_train=a.get_data(copy=False)[ia][:, :, ti],
                X_test=b.get_data(copy=False)[ib][:, :, tj],
                labels=confidence_labels(abs1, left['w1']), abs1=abs1, w1=float(left['w1']),
                source_domains=domains_a[ia], target_domains=domains_b[ib], trial_keys=keys_a[ia],
                train_times=a.times[ti], test_times=b.times[tj],
                ch_names=np.asarray(a.ch_names, dtype=str),
                ch_types=np.asarray(a.get_channel_types(), dtype=str),
                channel_positions=positions_a, sessions=ba['_eeg_session'].to_numpy(dtype=str),
                r1_original_indices=ia, s2_original_indices=ib, trial_audit=audit)


def _validate_trial_arrays(data):
    y = np.asarray(data['labels'])
    source, target = np.asarray(data['source_domains']), np.asarray(data['target_domains'])
    keys = np.asarray(data['trial_keys'])
    if (y.ndim != 1 or keys.shape != y.shape or source.shape != y.shape or target.shape != y.shape
            or not len(y) or len(set(keys)) != len(keys) or any(not str(key).strip() for key in keys)
            or not np.isin(y, [0, 1]).all()
            or not np.isin(source, ['dot', 'line']).all() or not np.isin(target, ['dot', 'line']).all()
            or np.any(source == target)):
        raise ValueError('Invalid paired labels, task domains or unique trial identities')


def fit_bidirectional(data, *, n_splits=100, test_size=.2, random_state=12345,
                      n_jobs=4, c_value=1., max_iter=3000):
    helper.validate_parameters(n_splits, test_size, random_state, n_jobs, c_value, max_iter)
    _validate_trial_arrays(data)
    x, z, y = np.asarray(data['X_train']), np.asarray(data['X_test']), np.asarray(data['labels'])
    if (x.ndim != 3 or z.ndim != 3 or x.shape[:2] != z.shape[:2] or len(x) != len(y)
            or x.shape[1] < 1 or x.shape[2] != len(data['train_times'])
            or z.shape[2] != len(data['test_times']) or not np.isfinite(x).all()
            or not np.isfinite(z).all()):
        raise ValueError('Invalid paired R1/S2 EEG arrays')
    split_indices = {}
    for direction in DIRECTIONS:
        source, target = direction.split('_to_')
        pool = np.flatnonzero((np.asarray(data['source_domains']) == source) &
                             (np.asarray(data['target_domains']) == target))
        if len(pool) < 4 or np.unique(y[pool]).size != 2 or np.min(np.bincount(y[pool].astype(int))) < 2:
            raise InsufficientTrials(direction + ': need at least two trials in each confidence class')
        try:
            cv = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=random_state)
            splits = [(pool[train], pool[test]) for train, test in cv.split(pool, y[pool])]
        except ValueError as exc:
            raise InsufficientTrials(direction + ': ' + str(exc)) from exc
        for train, test in splits:
            if set(data['trial_keys'][train]) & set(data['trial_keys'][test]):
                raise ValueError('Same trial appears in training and testing')
            if np.unique(y[train]).size != 2 or np.unique(y[test]).size != 2:
                raise InsufficientTrials(direction + ': a split has only one class')
        split_indices[direction] = splits

    def fit_split(train, test):
        model = helper.utils.make_fixed_logreg_classifier(
            random_state=random_state, c_value=c_value, max_iter=max_iter)
        decoder = GeneralizingEstimator(model, scoring='roc_auc', n_jobs=1, verbose=False)
        decoder.fit(x[train], y[train])
        return decoder.score(z[test], y[test])

    result, matrices = {}, []
    for direction in DIRECTIONS:
        splits = split_indices[direction]
        print('[FIT] %s: R1 train=%d, held-out S2 test=%d, repeats=%d' %
              (direction, len(splits[0][0]), len(splits[0][1]), n_splits), flush=True)
        matrices.append(np.asarray(Parallel(n_jobs=n_jobs, prefer='threads')(
            delayed(fit_split)(train, test) for train, test in splits)))
        result[direction + '_train_indices'] = np.asarray([train for train, test in splits])
        result[direction + '_test_indices'] = np.asarray([test for train, test in splits])
    raw = np.stack(matrices)
    if not np.isfinite(raw).all():
        raise RuntimeError('Nonfinite cross-lock ROC AUC')
    result.update(scores_raw=raw, scores_direction_mean=raw.mean(axis=1))
    return result


def analysis_config(n_splits=100, test_size=.2, random_state=12345, c_value=1., max_iter=3000):
    return dict(category=CATEGORY, train_lock='r1', test_lock='s2', target='w1',
                label_rule='abs1 >= sub2.w1', preprocessing_schema=helper.CS.PREPROCESSING_SCHEMA,
                baseline=list(helper.CS.S1_BASELINE_WINDOW), resample_hz=100,
                train_window=list(TRAIN_WINDOW), test_window=list(TEST_WINDOW),
                n_splits=n_splits, test_size=test_size, random_state=random_state,
                c_value=c_value, max_iter=max_iter, model='StandardScaler+L1_liblinear_balanced',
                cv='stratified_paired_trial_shuffle_split',
                physical_time_overlap_policy='keep_all_train_test_time_cells',
                aggregation='repeat_mean_within_each_direction_no_direction_average')


def _array_fingerprint(arrays):
    digest = hashlib.sha256()
    for array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(str((value.dtype.str, value.shape)).encode('utf-8'))
        digest.update(value.tobytes())
    return digest.hexdigest()


def make_payload(subject, data, result, config):
    fields = ('train_times', 'test_times', 'trial_keys', 'labels', 'abs1', 'w1',
              'source_domains', 'target_domains', 'ch_names', 'ch_types', 'channel_positions',
              'sessions', 'r1_original_indices', 's2_original_indices')
    payload = {key: np.asarray(data[key]) for key in fields}
    payload.update(result)
    payload.update(schema=SCHEMA, subject=subject, direction_order=np.asarray(DIRECTIONS),
                   meta_json=json.dumps(config, sort_keys=True, allow_nan=False),
                   data_fingerprint=_array_fingerprint([data['X_train'], data['X_test'],
                                                       data['labels'], data['trial_keys']]))
    validate_archive(payload, subject)
    return payload


def validate_archive(bundle, subject=None):
    """Reject incomplete directions, stale scientific definitions and bad CV audit."""
    def scalar(name):
        value = np.asarray(bundle[name])
        if value.ndim:
            raise ValueError('Expected scalar archive field: ' + name)
        return value.item()
    if scalar('schema') != SCHEMA:
        raise ValueError('Unknown R1/S2 dot-line schema')
    sid = scalar('subject')
    if not isinstance(sid, str) or re.fullmatch(r'sub\d+', sid) is None or (subject and sid != subject):
        raise ValueError('Archive subject differs from requested subject')
    meta = json.loads(scalar('meta_json'))
    helper.validate_parameters(meta['n_splits'], meta['test_size'], meta['random_state'], 1,
                               meta['c_value'], meta['max_iter'])
    if meta != analysis_config(meta['n_splits'], meta['test_size'], meta['random_state'],
                               meta['c_value'], meta['max_iter']):
        raise ValueError('Archive scientific configuration differs from this analysis')
    if not np.array_equal(bundle['direction_order'], DIRECTIONS):
        raise ValueError('Both canonical directions are required in order')
    _validate_trial_arrays(bundle)
    keys = np.asarray(bundle['trial_keys']).astype(str)
    if not all(key.startswith(sid + ':sess') for key in keys):
        raise ValueError('Trial keys do not belong to the archived subject')
    for key, window in (('train_times', TRAIN_WINDOW), ('test_times', TEST_WINDOW)):
        if len(window_indices(bundle[key], window)) != len(bundle[key]):
            raise ValueError('Archive time axis includes samples outside the requested window')
    y = np.asarray(bundle['labels'])
    if not np.array_equal(y, confidence_labels(bundle['abs1'], scalar('w1'))):
        raise ValueError('Confidence labels do not match abs1 >= individual w1')
    channels = np.asarray(bundle['ch_names'])
    if channels.ndim != 1 or not len(channels) or len(set(channels)) != len(channels):
        raise ValueError('Invalid channel names')
    if np.asarray(bundle['ch_types']).shape != channels.shape:
        raise ValueError('Invalid channel types')
    if np.asarray(bundle['channel_positions']).shape != (len(channels), 3):
        raise ValueError('Invalid channel positions')
    for name in ('sessions', 'r1_original_indices', 's2_original_indices'):
        if np.asarray(bundle[name]).shape != y.shape:
            raise ValueError('Invalid paired-trial audit: ' + name)
    for name in ('r1_original_indices', 's2_original_indices'):
        values = np.asarray(bundle[name])
        if not np.issubdtype(values.dtype, np.integer) or np.any(values < 0) or len(set(values)) != len(values):
            raise ValueError('Invalid original trial indices')
    for direction in DIRECTIONS:
        source, target = direction.split('_to_')
        pool = np.flatnonzero((np.asarray(bundle['source_domains']) == source) &
                             (np.asarray(bundle['target_domains']) == target))
        train, test = (np.asarray(bundle[direction + suffix]) for suffix in ('_train_indices', '_test_indices'))
        n_test = int(np.ceil(len(pool) * meta['test_size']))
        if train.shape != (meta['n_splits'], len(pool) - n_test) or test.shape != (meta['n_splits'], n_test):
            raise ValueError('Incomplete direction or incorrect paired train/test sizes')
        for a, b in zip(train, test):
            if (not np.issubdtype(a.dtype, np.integer) or not np.issubdtype(b.dtype, np.integer)
                    or len(set(a)) != len(a) or len(set(b)) != len(b)
                    or set(a) & set(b) or set(a) | set(b) != set(pool)):
                raise ValueError('Invalid paired train/test split or trial leakage')
            if np.unique(y[a]).size != 2 or np.unique(y[b]).size != 2:
                raise ValueError('Single-class CV split cannot estimate ROC AUC')
        expected = list(StratifiedShuffleSplit(n_splits=meta['n_splits'], test_size=meta['test_size'],
            random_state=meta['random_state']).split(pool, y[pool]))
        if (not np.array_equal(train, [pool[a] for a, b in expected])
                or not np.array_equal(test, [pool[b] for a, b in expected])):
            raise ValueError('CV indices differ from the declared stratified shuffle splits')
    shape = (len(bundle['train_times']), len(bundle['test_times']))
    raw = np.asarray(bundle['scores_raw'])
    means = np.asarray(bundle['scores_direction_mean'])
    if (raw.shape != (2, meta['n_splits']) + shape or means.shape != (2,) + shape
            or not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1))
            or not np.allclose(means, raw.mean(axis=1), rtol=0, atol=1e-12)
            or 'scores_mean' in bundle):
        raise ValueError('Invalid scores, CV means, or an unwanted cross-direction average')
    if re.fullmatch(r'[0-9a-f]{64}', scalar('data_fingerprint')) is None:
        raise ValueError('Missing input fingerprint')
    return meta


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, payload):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def run_subject(args):
    if re.fullmatch(r'sub\d+', args.subject) is None:
        raise ValueError('Subject must be named subXX')
    helper.validate_parameters(args.n_splits, args.test_size, args.random_state, args.n_jobs,
                               args.c_value, args.max_iter)
    root = Path(args.project_root).resolve()
    directory = root / 'results' / 'decoding_r1_s2_dot_line_discrete' / args.subject
    directory.mkdir(parents=True, exist_ok=True)
    status_path = directory / status_name(args.subject)
    status = dict(schema=SCHEMA, subject=args.subject, status='running')
    _write_json(status_path, status)
    try:
        loaded = []
        for lock in ('r1', 's2'):
            request = helper.utils.resolve_decoding_request(args.subject, lock, 'w1', 'generalization')
            loaded.append(helper.load_data_for_request(args.subject, request, root))
        data = pair_inputs(loaded[0], loaded[1], args.subject)
        options = dict(n_splits=args.n_splits, test_size=args.test_size, random_state=args.random_state,
                       c_value=args.c_value, max_iter=args.max_iter)
        result = fit_bidirectional(data, n_jobs=args.n_jobs, **options)
        payload = make_payload(args.subject, data, result, analysis_config(**options))
        archive = directory / archive_name(args.subject)
        temporary = archive.with_name(archive.name + '.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, **payload)
        data['trial_audit'].to_csv(directory / (args.subject + '_' + CONDITION + '_trial_audit_discrete.csv'), index=False)
        temporary.replace(archive)
        status.update(status='complete', archive_sha256=file_sha256(archive),
                      n_paired_trials=len(data['labels']), n_splits=args.n_splits,
                      directions={direction: dict(n_train=len(result[direction + '_train_indices'][0]),
                          n_test=len(result[direction + '_test_indices'][0]),
                          sessions=sorted(set(data['sessions'][result[direction + '_train_indices'][0]])))
                          for direction in DIRECTIONS})
        _write_json(status_path, status)
        print('[SAVE] ' + str(archive), flush=True)
        return payload
    except InsufficientTrials as exc:
        status.update(status='skipped', reason=str(exc))
        _write_json(status_path, status)
        print('[SKIP] %s: %s' % (args.subject, exc), flush=True)
        return None
    except Exception as exc:
        status.update(status='failed', reason=type(exc).__name__ + ': ' + str(exc))
        _write_json(status_path, status)
        raise


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subject', default=sub)
    parser.add_argument('--project-root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--n-jobs', type=int, default=n_jobs)
    parser.add_argument('--n-splits', type=int, default=n_splits)
    parser.add_argument('--test-size', type=float, default=test_size,
                        help='Paired held-out trial fraction; no separate validation')
    parser.add_argument('--random-state', type=int, default=random_state)
    parser.add_argument('--c-value', type=float, default=c_value)
    parser.add_argument('--max-iter', type=int, default=max_iter)
    return parser


def main(argv=None):
    return run_subject(build_arg_parser().parse_args(argv))


if __name__ == '__main__':
    main()
