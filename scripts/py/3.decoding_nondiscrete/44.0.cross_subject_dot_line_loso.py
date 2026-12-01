"""Pool every other person's source trials; test one person's opposite form.

Prepare freezes a hashed cohort and common channel order. Each fold fits one
fixed train-only scaled L1 classifier per time point; target labels only score.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

CATEGORY = 'nondiscrete'
sub = 'sub18'
load_data = 's1'
decode_type = 'w1'
direction = 'dot_to_line'
analysis = 'fold'
subjects = None
n_jobs = 4
random_state = 12345
c_value = 1.0
max_iter = 3000
cohort_file = None
PROJECT_ROOT = Path(__file__).resolve().parents[3]
ANALYSIS_KIND = 'dot_line_loso_decoding'
DIRECTIONS = ('dot_to_line', 'line_to_dot')
COHORT_SCHEMA = 'dot-line-loso-cohort-v1'
INPUT_SCHEMA = 'dot-line-loso-input-v1'
FOLD_SCHEMA = 'dot-line-loso-fold-v1'


def _load_local_dependencies():
    folder = Path(__file__).resolve().parent
    namespace = '_dot_line_loso_' + CATEGORY + '_' + hashlib.sha256(str(folder).encode()).hexdigest()[:12]
    names = ('common_settings', 'eeg_baseline', 'utils')
    saved, modules = {name: sys.modules.get(name) for name in names}, {}
    try:
        for name in names:
            spec = importlib.util.spec_from_file_location(namespace + '_' + name, folder / (name + '.py'))
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            sys.modules[name] = module
            spec.loader.exec_module(module)
            modules[name] = module
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    if Path(modules['common_settings'].CLEAN_EEG_ROOT).name != 'clean_' + CATEGORY:
        raise RuntimeError('Category/config mismatch: ' + CATEGORY)
    return modules['common_settings'], modules['utils']


CS, utils = _load_local_dependencies()


def _integers(values, name):
    values = pd.to_numeric(values, errors='raise').to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise ValueError('{} must contain finite integers'.format(name))
    return values.astype(int)


def classify_domains(epochs, behavior, subject, lock):
    """Embedded audited 38 reader: markers and counterbalancing must agree."""
    if lock not in ('s1', 'r1', 's2') or re.fullmatch(r'sub\d+', subject) is None:
        raise ValueError('Invalid subject or lock')
    md = epochs.metadata
    code_column = 's2_code' if lock == 's2' else 's1_code'
    required = {'subject', 'session', 'lock', 'trial_id', 'trial_key', code_column}
    b_required = {'id', 'id_sess', '_eeg_session', '_epoch_trial_id', '_epoch_trial_key'}
    if md is None or not required.issubset(md.columns):
        raise ValueError('Missing EEG provenance: {}'.format(sorted(required)))
    if not b_required.issubset(behavior.columns) or len(md) != len(behavior):
        raise ValueError('Missing/misaligned behavior trial provenance')
    sid = int(subject[3:])
    session, trial = _integers(md['session'], 'session'), _integers(md['trial_id'], 'trial_id')
    if np.any(session < 1) or np.any(trial < 0):
        raise ValueError('Invalid session/trial_id')
    if not md['subject'].astype(str).eq(subject).all() or not md['lock'].eq(lock).all():
        raise ValueError('EEG subject/lock differs from requested condition')
    if not np.all(_integers(behavior['id'], 'behavior id') == sid):
        raise ValueError('Behavior belongs to another subject')
    expected_sessions = np.asarray(['sess{}'.format(s) for s in session])
    if not np.array_equal(behavior['_eeg_session'].astype(str), expected_sessions):
        raise ValueError('Behavior/EEG session mismatch')
    if not np.array_equal(utils.behavior_sessions_to_eeg_sessions(behavior['id_sess']), expected_sessions):
        raise ValueError('Behavior id_sess mismatch')
    keys = md['trial_key'].astype(str).to_numpy()
    if any(not key.startswith('{}:sess{}:'.format(subject, s)) or not key.endswith(':{}'.format(i))
           for key, s, i in zip(keys, session, trial)):
        raise ValueError('trial_key conflicts with subject/session/trial_id')
    if len(np.unique(keys)) != len(keys) or md[['session', 'trial_id']].duplicated().any():
        raise ValueError('Duplicate trial identity')
    if (not np.array_equal(trial, _integers(behavior['_epoch_trial_id'], 'aligned trial_id'))
            or not np.array_equal(keys, behavior['_epoch_trial_key'].astype(str))):
        raise ValueError('Behavior/EEG trial identity mismatch')
    codes = _integers(md[code_column], code_column)
    if not np.isin(codes, [11, 12, 21, 22]).all():
        raise ValueError('Unknown task marker in ' + code_column)
    if lock in ('s1', 's2') and not np.array_equal(epochs.events[:, 2], codes):
        raise ValueError('Epoch events differ from saved task markers')
    domains = np.where(np.isin(codes, [11, 12]), 'dot', 'line')
    expected_dot = (sid + session) % 2 == 1
    if lock == 's2':
        expected_dot = ~expected_dot
    if not np.array_equal(domains == 'dot', expected_dot):
        raise ValueError('Task marker conflicts with subject/session counterbalancing')
    return domains


def load_data_for_request(subject, request, project_root):
    """Embedded audited 38 v2 baseline/trial reader, with category-dynamic root."""
    root = Path(project_root)
    behavior_dir = root / 'data' / 'behavior_for_behavior'
    sid = int(subject[3:])
    frame = utils.read_behavior(behavior_dir / CS.BEHAVIOR_FILENAME)
    sessions = utils.get_behavior_sessions_for_subject(frame, sid)
    behavior = utils.get_behavior_blocks_by_sessions(frame, sid, sessions)
    blocks = [behavior.loc[behavior['id_sess'].astype(str) == str(s)].copy() for s in sessions]
    eeg_sessions = utils.behavior_sessions_to_eeg_sessions(sessions)
    epochs, aligned = utils.read_selected_session_epochs(
        root / 'data' / ('clean_' + CATEGORY) / subject, request, blocks, eeg_sessions)
    w1 = None
    if request['decode_type'] == 'w1':
        fit = utils.read_fit_par(behavior_dir / CS.FIT_PAR_FILENAME)
        w1 = utils.get_subject_w1(fit, sid, model=CS.FIT_PAR_MODEL)
    return dict(subject=subject, epochs=epochs, beh_aligned=aligned, w1=w1,
                behavior_sessions=sessions, keep_sessions=eeg_sessions)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _atomic(path, payload, npz=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'wb') as stream:
            if npz:
                np.savez_compressed(stream, **payload)
            else:
                stream.write((_json(payload) + '\n').encode('utf-8'))
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _subjects(subjects):
    subjects = list(subjects)
    if (len(subjects) < 2 or len(set(subjects)) != len(subjects)
            or any(not isinstance(s, str) or re.fullmatch(r'sub\d+', s) is None for s in subjects)):
        raise ValueError('Require at least two unique declared subN subjects')
    return subjects


def model_config(random_state=12345, c_value=1., max_iter=3000):
    if (isinstance(random_state, (bool, np.bool_)) or not isinstance(random_state, (int, np.integer))
            or not 0 <= random_state < 2**32 or isinstance(max_iter, (bool, np.bool_))
            or not isinstance(max_iter, (int, np.integer)) or max_iter < 1
            or not np.isfinite(c_value) or c_value <= 0):
        raise ValueError('Invalid seed, C or max_iter')
    return dict(penalty='l1', solver='liblinear', class_weight='balanced', scaler='StandardScaler',
                random_state=int(random_state), c_value=float(c_value), max_iter=int(max_iter),
                training='all_other_subject_source_trials', train_fraction=1.0)


def _validate_record(record, subject):
    needed = ('X', 'y', 'domains', 'sessions', 'trial_keys', 'times', 'ch_names')
    if any(key not in record for key in needed):
        raise ValueError('Missing record fields for ' + subject)
    r = {key: np.asarray(value) for key, value in record.items()}
    X, y, times, channels = r['X'], r['y'], r['times'], r['ch_names']
    if (X.ndim != 3 or min(X.shape) < 1 or y.shape != (len(X),) or not np.isin(y, [0, 1]).all()
            or times.ndim != 1 or len(times) != X.shape[2] or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or not np.isfinite(X).all()
            or channels.shape != (X.shape[1],) or len(np.unique(channels)) != len(channels)):
        raise ValueError('Invalid X/y/time/channel data for ' + subject)
    for key in ('domains', 'sessions', 'trial_keys'):
        if r[key].shape != y.shape or r[key].dtype.kind not in 'US' or np.any(r[key] == ''):
            raise ValueError('Invalid ' + key + ' for ' + subject)
    if set(r['domains']) != {'dot', 'line'} or len(np.unique(r['trial_keys'])) != len(y):
        raise ValueError('Missing domain or duplicate trial identity for ' + subject)
    if any(not key.startswith(subject + ':') for key in r['trial_keys']):
        raise ValueError('Trial identity belongs to another subject')
    if channels.dtype.kind not in 'US' or np.any(channels == ''):
        raise ValueError('Invalid channel names')
    if 'abs1' in r or 'w1' in r:
        if ('abs1' not in r or 'w1' not in r or r['abs1'].shape != y.shape
                or r['w1'].shape != () or not np.isfinite(r['w1'])
                or not np.isfinite(r['abs1']).all()
                or not np.array_equal(y, (r['abs1'] >= r['w1']).astype(int))):
            raise ValueError('Invalid individual w1 label for ' + subject)
    return r


def run_loso_fold(records, heldout, direction, *, n_jobs=4, random_state=12345,
                  c_value=1., max_iter=3000):
    """Synthetic-testable LOSO; all arrays retain their input trial identity."""
    model_config(random_state, c_value, max_iter)
    if isinstance(n_jobs, (bool, np.bool_)) or not isinstance(n_jobs, (int, np.integer)) or n_jobs < 1:
        raise ValueError('n_jobs must be a positive integer')
    subjects = _subjects(records)
    if heldout not in subjects or direction not in DIRECTIONS:
        raise ValueError('Unknown heldout subject or direction')
    records = {s: _validate_record(records[s], s) for s in subjects}
    test = records[heldout]
    keys = np.concatenate([r['trial_keys'] for r in records.values()])
    if len(np.unique(keys)) != len(keys):
        raise ValueError('Trial identities overlap across subjects')
    for r in records.values():
        if not np.array_equal(r['times'], test['times']) or not np.array_equal(r['ch_names'], test['ch_names']):
            raise ValueError('Cohort time/channel alignment mismatch')
    source, target = direction.split('_to_')
    train_subjects = [s for s in subjects if s != heldout]
    indices = {s: np.flatnonzero(records[s]['domains'] == source) for s in train_subjects}
    target_indices = np.flatnonzero(test['domains'] == target)
    train_X = np.concatenate([records[s]['X'][indices[s]] for s in train_subjects])
    train_y = np.concatenate([records[s]['y'][indices[s]] for s in train_subjects]).astype(int)
    result = dict(status='done', reason='', times=test['times'], ch_names=test['ch_names'],
        target_y=test['y'][target_indices].astype(int), target_indices=target_indices,
        target_sessions=test['sessions'][target_indices], target_trial_keys=test['trial_keys'][target_indices],
        train_subjects=np.asarray(train_subjects), train_y=train_y,
        train_trial_keys=np.concatenate([records[s]['trial_keys'][indices[s]] for s in train_subjects]),
        train_trial_subjects=np.concatenate([np.repeat(s, len(indices[s])) for s in train_subjects]),
        train_indices=np.concatenate([indices[s] for s in train_subjects]))
    for name, labels in [('target', result['target_y']), ('pooled source', train_y)]:
        if np.unique(labels).size < 2:
            result.update(status='skipped', reason=name + ': single-class label',
                target_decision=np.full((len(target_indices), len(test['times'])), np.nan),
                scores_test_mean=np.full(len(test['times']), np.nan))
            return result

    print('[FIT] {} {}: {} source trials from {} other subjects; {} target trials'.format(
        heldout, direction, len(train_y), len(train_subjects), len(target_indices)), flush=True)
    def fit_time(t):
        model = utils.make_fixed_logreg_classifier(random_state=random_state, c_value=c_value, max_iter=max_iter)
        model.fit(train_X[:, :, t], train_y)
        return model.decision_function(test['X'][target_indices, :, t])

    margins = np.asarray(Parallel(n_jobs=n_jobs, prefer='threads')(
        delayed(fit_time)(t) for t in range(len(test['times'])))).T
    if not np.isfinite(margins).all():
        raise RuntimeError('Nonfinite fitted target margins')
    result.update(target_decision=margins,
        scores_test_mean=np.asarray([roc_auc_score(result['target_y'], margins[:, t])
                                    for t in range(margins.shape[1])]))
    return result


def cohort_path(project_root, lock):
    if lock not in ('s1', 's2'):
        raise ValueError('Use s1 or s2')
    return Path(project_root) / 'results' / ('decoding_dot_line_loso_inputs_' + CATEGORY) / (lock + '_w1') / 'cohort.json'


def fold_path(project_root, subject, lock, direction):
    if re.fullmatch(r'sub\d+', subject) is None or lock not in ('s1', 's2') or direction not in DIRECTIONS:
        raise ValueError('Invalid fold identity')
    name = '{}_{}_w1_{}_sliding_loso_scores_{}.npz'.format(subject, lock, direction, CATEGORY)
    return Path(project_root) / 'results' / ('decoding_dot_line_loso_' + CATEGORY) / subject / name


def input_fingerprint(record):
    digest = hashlib.sha256()
    for key in sorted(record):
        array = np.asarray(record[key])
        if array.dtype.hasobject:
            raise ValueError('Object arrays cannot be audited')
        digest.update(_json([key, array.dtype.str, list(array.shape)]).encode('utf-8'))
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _cohort_id(manifest):
    return hashlib.sha256(_json({k: v for k, v in manifest.items()
                                if k not in ('cohort_id', '_path')}).encode('utf-8')).hexdigest()


def preprocessing_config(lock):
    request = utils.resolve_decoding_request('sub1', lock, 'w1', 'sliding')
    return dict(preprocessing_schema=request['preprocessing_schema'], baseline=list(request['baseline']),
                crop=list(request['crop']), resample_hz=request['resample_hz'],
                label_rule='abs1 >= subject_w1', label_schema=CS.CONFIDENCE_LABEL_SCHEMA)


def prepare_cohort(project_root, subjects, lock, decode_type='w1', *, n_jobs=4,
                   random_state=12345, c_value=1., max_iter=3000):
    """Read v2 inputs once, align channels, freeze content-addressed caches."""
    subjects = _subjects(subjects)
    if decode_type != 'w1':
        raise ValueError('LOSO requires w1')
    path = cohort_path(project_root, lock)
    config = model_config(random_state, c_value, max_iter)
    records, common_channels, times, preprocessing = {}, None, None, None
    for subject in subjects:
        print('[LOAD] {} {} {}'.format(CATEGORY, lock, subject), flush=True)
        request = utils.resolve_decoding_request(subject, lock, 'w1', 'sliding')
        loaded = load_data_for_request(subject, request, project_root)
        epochs, behavior = loaded['epochs'], loaded['beh_aligned']
        domains = classify_domains(epochs, behavior, subject, lock)
        abs1 = behavior['abs1'].to_numpy(dtype=float)
        if not np.isfinite(abs1).all() or loaded['w1'] is None or not np.isfinite(float(loaded['w1'])):
            raise ValueError('Invalid individual confidence inputs: ' + subject)
        y, _ = utils.select_sliding_label(behavior, request, loaded['w1'])
        current = preprocessing_config(lock)
        if preprocessing is not None and current != preprocessing:
            raise ValueError('Inconsistent cohort preprocessing')
        preprocessing = current
        if times is not None and not np.array_equal(times, epochs.times):
            raise ValueError('Cohort time grid mismatch')
        times = np.asarray(epochs.times)
        channels = list(epochs.ch_names)
        common_channels = channels if common_channels is None else [c for c in common_channels if c in channels]
        record = dict(X=epochs.get_data(copy=True), y=np.asarray(y, int), domains=domains,
            sessions=behavior['_eeg_session'].to_numpy(dtype=str),
            trial_keys=behavior['_epoch_trial_key'].to_numpy(dtype=str), times=times,
            ch_names=np.asarray(channels), abs1=abs1,
            w1=float(loaded['w1']))
        _validate_record(record, subject)
        records[subject] = record
    if not common_channels:
        raise ValueError('Cohort has no common channel')
    manifest = dict(schema=COHORT_SCHEMA, category=CATEGORY, lock=lock, load_data=lock,
        decode_type='w1', subjects=subjects, times=times.tolist(), ch_names=common_channels,
        preprocessing=preprocessing, model_config=config, subject_files={})
    for subject, record in records.items():
        record['X'] = record['X'][:, [list(record['ch_names']).index(c) for c in common_channels], :]
        record.update(ch_names=np.asarray(common_channels), subject=subject, schema=INPUT_SCHEMA,
            category=CATEGORY, lock=lock, decode_type='w1', preprocessing_json=_json(preprocessing))
        fingerprint = input_fingerprint(record)
        record['input_fingerprint'] = fingerprint
        target = path.parent / (subject + '_' + fingerprint + '.npz')
        _atomic(target, record, npz=True)
        manifest['subject_files'][subject] = dict(file=target.name, sha256=_sha256(target),
                                                   input_fingerprint=fingerprint)
    manifest['cohort_id'] = _cohort_id(manifest)
    _atomic(path, manifest)
    read_cohort(path)
    print('[PREPARED] ' + str(path), flush=True)
    return path


def read_cohort(path, verify_files=True):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding='utf-8'))
    required = {'schema', 'category', 'lock', 'load_data', 'decode_type', 'subjects', 'times',
                'ch_names', 'preprocessing', 'model_config', 'subject_files', 'cohort_id'}
    if not required.issubset(manifest) or manifest['schema'] != COHORT_SCHEMA or manifest['category'] != CATEGORY:
        raise ValueError('Cohort schema/category mismatch')
    _subjects(manifest['subjects'])
    if (manifest['lock'] not in ('s1', 's2') or manifest['load_data'] != manifest['lock']
            or manifest['decode_type'] != 'w1' or manifest['cohort_id'] != _cohort_id(manifest)
            or set(manifest['subject_files']) != set(manifest['subjects'])):
        raise ValueError('Cohort condition/identity mismatch')
    config = manifest['model_config']
    expected = model_config(config['random_state'], config['c_value'], config['max_iter'])
    if config != expected:
        raise ValueError('Cohort model configuration mismatch')
    times, channels = np.asarray(manifest['times']), np.asarray(manifest['ch_names'])
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or channels.ndim != 1 or not len(channels) or channels.dtype.kind not in 'US'
            or len(np.unique(channels)) != len(channels) or np.any(channels == '')
            or manifest['preprocessing'] != preprocessing_config(manifest['lock'])):
        raise ValueError('Cohort time/channel/preprocessing mismatch')
    manifest['_path'] = path
    for subject in manifest['subjects']:
        entry = manifest['subject_files'][subject]
        relative = Path(entry['file'])
        resolved = (path.parent / relative).resolve()
        if relative.is_absolute() or resolved.parent != path.parent:
            raise ValueError('Cache path must stay inside cohort directory')
        if verify_files and _sha256(resolved) != entry['sha256']:
            raise ValueError('Cache SHA256 mismatch: ' + subject)
    return manifest


def load_cohort_records(manifest, verify_files=True):
    expected_id = manifest['cohort_id'] if isinstance(manifest, dict) else None
    manifest = read_cohort(manifest['_path'] if isinstance(manifest, dict) else manifest, verify_files)
    if expected_id is not None and manifest['cohort_id'] != expected_id:
        raise ValueError('Cohort changed since the fold validated its manifest')
    records = {}
    for subject in manifest['subjects']:
        entry = manifest['subject_files'][subject]
        with np.load(manifest['_path'].parent / entry['file'], allow_pickle=False) as bundle:
            r = {key: bundle[key] for key in bundle.files}
        for key, expected in [('schema', INPUT_SCHEMA), ('category', CATEGORY), ('subject', subject),
                              ('lock', manifest['lock']), ('decode_type', 'w1'),
                              ('preprocessing_json', _json(manifest['preprocessing']))]:
            if key not in r or r[key].shape != () or r[key].item() != expected:
                raise ValueError('Cache metadata mismatch: ' + key)
        fingerprint = r.pop('input_fingerprint').item()
        if fingerprint != entry['input_fingerprint'] or fingerprint != input_fingerprint(r):
            raise ValueError('Cache input fingerprint mismatch: ' + subject)
        r = _validate_record(r, subject)
        if (not np.array_equal(r['times'], manifest['times']) or not np.array_equal(r['ch_names'], manifest['ch_names'])
                or r['abs1'].shape != r['y'].shape or not np.isfinite(r['abs1']).all()
                or r['w1'].shape != () or not np.isfinite(r['w1'])
                or not np.array_equal(r['y'], (r['abs1'] >= r['w1']).astype(int))):
            raise ValueError('Cache label/channel/time mismatch: ' + subject)
        records[subject] = r
    return records


def run_subject(args):
    path = fold_path(args.project_root, args.subject, args.load_data, args.direction)
    status_path = path.with_name(path.stem.replace('_scores_', '_status_') + '.json')
    state = dict(schema=FOLD_SCHEMA, category=CATEGORY, sub=args.subject, load_data=args.load_data,
                 decode_type=args.decode_type, direction=args.direction, status='running', reason='')
    _atomic(status_path, state)
    try:
        if args.decode_type != 'w1':
            raise ValueError('LOSO requires w1')
        manifest = read_cohort(args.cohort_file or cohort_path(args.project_root, args.load_data))
        if manifest['lock'] != args.load_data or manifest['model_config'] != model_config(
                args.random_state, args.c_value, args.max_iter):
            raise ValueError('Requested fold differs from frozen cohort')
        records = load_cohort_records(manifest, verify_files=False)
        result = run_loso_fold(records, args.subject, args.direction, n_jobs=args.n_jobs,
            random_state=args.random_state, c_value=args.c_value, max_iter=args.max_iter)
        result.update(schema=FOLD_SCHEMA, schema_version=FOLD_SCHEMA, analysis_kind=ANALYSIS_KIND,
            category=CATEGORY, sub=args.subject, load_data=args.load_data, lock=args.load_data,
            decode_type='w1', direction=args.direction, decode_method='sliding',
            cohort_id=manifest['cohort_id'], cohort_file=str(manifest['_path']),
            cohort_subjects=np.asarray(manifest['subjects']), model_config_json=_json(manifest['model_config']),
            preprocessing_json=_json(manifest['preprocessing']),
            input_sha256_json=_json({s: manifest['subject_files'][s]['sha256'] for s in manifest['subjects']}))
        _atomic(path, result, npz=True)
        state.update(status=result['status'], reason=result['reason'], cohort_id=manifest['cohort_id'])
        _atomic(status_path, state)
        print('[{}] {}'.format(result['status'].upper(), path), flush=True)
        return result
    except Exception as exc:
        state.update(status='failed', reason=type(exc).__name__ + ': ' + str(exc))
        _atomic(status_path, state)
        raise


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', choices=('prepare', 'fold'), default=analysis)
    parser.add_argument('--subject', default=sub)
    parser.add_argument('--subjects', nargs='+', default=subjects)
    parser.add_argument('--load-data', choices=('s1', 's2'), default=load_data)
    parser.add_argument('--decode-type', choices=('w1',), default=decode_type)
    parser.add_argument('--direction', choices=DIRECTIONS, default=direction)
    parser.add_argument('--cohort-file', type=Path, default=cohort_file)
    parser.add_argument('--project-root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--n-jobs', type=int, default=n_jobs)
    parser.add_argument('--random-state', type=int, default=random_state)
    parser.add_argument('--c-value', type=float, default=c_value)
    parser.add_argument('--max-iter', type=int, default=max_iter)
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    if args.analysis == 'prepare':
        if not args.subjects:
            raise ValueError('--subjects is required to freeze a cohort')
        return prepare_cohort(args.project_root, args.subjects, args.load_data, args.decode_type,
            n_jobs=args.n_jobs, random_state=args.random_state, c_value=args.c_value, max_iter=args.max_iter)
    return run_subject(args)


if __name__ == '__main__':
    main()
