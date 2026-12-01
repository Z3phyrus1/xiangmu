"""Within-subject dot/line transfer: source 80% training, whole target test.

Edit the variables below and run directly, or use the matching CLI options.
Task stage and prediction label are independent (w1 always labels abs1).
"""
import argparse
import importlib.util
import hashlib
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from mne.decoding import SlidingEstimator
from sklearn.utils import resample

CATEGORY = 'nondiscrete'


def _load_local_dependencies():
    """Bind this category's modules without changing other imports in the process."""
    folder = Path(__file__).resolve().parent
    namespace = '_dot_line_' + CATEGORY + '_' + hashlib.sha256(str(folder).encode()).hexdigest()[:12]
    names = ('common_settings', 'eeg_baseline', 'utils')
    saved = {name: sys.modules.get(name) for name in names}
    modules = {}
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
    config = modules['common_settings']
    if Path(config.CLEAN_EEG_ROOT).name != 'clean_' + CATEGORY:
        raise RuntimeError('Category/config mismatch: ' + CATEGORY)
    return config, modules['utils']


CS, utils = _load_local_dependencies()

# ===== Change these variables, or let 38.1 generate customized Python/shell =====
sub = 'sub18'
load_data = 's1'
decode_type = 'acc1'
direction = 'dot_to_line'
decode_method = 'sliding'
n_jobs = 4
n_splits = 100
test_size = .2  # Fraction of SOURCE trials left unused in each repetition.
random_state = 12345
c_value = 1.0
max_iter = 3000

ANALYSIS_KIND = 'dot_line_cross_decoding'
DIRECTIONS = ('dot_to_line', 'line_to_dot')
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class InsufficientTrials(ValueError):
    """A valid condition cannot produce a stratified, two-class AUC estimate."""


def _integers(values, name):
    values = pd.to_numeric(values, errors='raise').to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise ValueError(f'{name} must contain finite integers')
    return values.astype(int)


def classify_domains(epochs, behavior, subject, lock):
    """Resolve actual task markers, checking v2 provenance and counterbalancing."""
    if lock not in ('s1', 'r1', 's2') or re.fullmatch(r'sub\d+', subject) is None:
        raise ValueError('Invalid subject or lock')
    md = epochs.metadata
    code_column = 's2_code' if lock == 's2' else 's1_code'
    required = {'subject', 'session', 'lock', 'trial_id', 'trial_key', code_column}
    b_required = {'id', 'id_sess', '_eeg_session', '_epoch_trial_id', '_epoch_trial_key'}
    if md is None or not required.issubset(md.columns):
        raise ValueError(f'Missing EEG provenance: {sorted(required)}')
    if not b_required.issubset(behavior.columns) or len(md) != len(behavior):
        raise ValueError('Missing/misaligned behavior trial provenance')
    sid = int(subject[3:])
    session = _integers(md['session'], 'session')
    trial = _integers(md['trial_id'], 'trial_id')
    if np.any(session < 1) or np.any(trial < 0):
        raise ValueError('Invalid session/trial_id')
    if not md['subject'].astype(str).eq(subject).all() or not md['lock'].eq(lock).all():
        raise ValueError('EEG subject/lock differs from requested condition')
    if not np.all(_integers(behavior['id'], 'behavior id') == sid):
        raise ValueError('Behavior belongs to another subject')
    expected_sessions = np.asarray([f'sess{s}' for s in session])
    if not np.array_equal(behavior['_eeg_session'].astype(str), expected_sessions):
        raise ValueError('Behavior/EEG session mismatch')
    behavior_sessions = utils.behavior_sessions_to_eeg_sessions(behavior['id_sess'])
    if not np.array_equal(behavior_sessions, expected_sessions):
        raise ValueError('Behavior id_sess mismatch')
    keys = md['trial_key'].astype(str).to_numpy()
    if any(not key.startswith(f'{subject}:sess{s}:') or not key.endswith(f':{i}')
           for key, s, i in zip(keys, session, trial)):
        raise ValueError('trial_key conflicts with subject/session/trial_id')
    if len(np.unique(keys)) != len(keys) or md[['session', 'trial_id']].duplicated().any():
        raise ValueError('Duplicate trial identity')
    if (not np.array_equal(trial, _integers(behavior['_epoch_trial_id'], 'aligned trial_id'))
            or not np.array_equal(keys, behavior['_epoch_trial_key'].astype(str))):
        raise ValueError('Behavior/EEG trial identity mismatch')
    codes = _integers(md[code_column], code_column)
    if not np.isin(codes, [11, 12, 21, 22]).all():
        raise ValueError(f'Unknown task marker in {code_column}')
    if lock in ('s1', 's2') and not np.array_equal(epochs.events[:, 2], codes):
        raise ValueError('Epoch events differ from saved task markers')
    domains = np.where(np.isin(codes, [11, 12]), 'dot', 'line')
    expected_dot = (sid + session) % 2 == 1
    if lock == 's2':
        expected_dot = ~expected_dot
    if not np.array_equal(domains == 'dot', expected_dot):
        raise ValueError('Task marker conflicts with subject/session counterbalancing')
    return domains


def validate_parameters(n_splits, test_size, random_state, n_jobs, c_value, max_iter):
    for name, value in [('n_splits', n_splits), ('n_jobs', n_jobs), ('max_iter', max_iter)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    if (isinstance(random_state, (bool, np.bool_))
            or not isinstance(random_state, (int, np.integer)) or not 0 <= random_state < 2**32):
        raise ValueError('random_state must be a valid nonnegative seed')
    if not np.isfinite(test_size) or not 0 < test_size < 1:
        raise ValueError('test_size must be between 0 and 1')
    if not np.isfinite(c_value) or c_value <= 0:
        raise ValueError('c_value must be positive and finite')


def run_cross_decoding(X, y, domains, times, direction, *, n_splits=100,
                       test_size=.2, random_state=12345, n_jobs=4,
                       c_value=1., max_iter=3000):
    """Fit a stratified source subsample; score only all opposite-task trials."""
    validate_parameters(n_splits, test_size, random_state, n_jobs, c_value, max_iter)
    X, y, domains, times = map(np.asarray, (X, y, domains, times))
    if direction not in DIRECTIONS:
        raise ValueError(f'Unknown direction: {direction}')
    if (X.ndim != 3 or X.shape[1] < 1 or y.shape != (len(X),)
            or domains.shape != y.shape or X.shape[2] != len(times)
            or times.ndim != 1 or len(times) < 2 or np.any(np.diff(times) <= 0)
            or not np.isfinite(times).all() or not np.isfinite(X).all()):
        raise ValueError('Invalid X/y/domain/time shapes or nonfinite data')
    if not np.isin(y, [0, 1]).all() or not np.isin(domains, ['dot', 'line']).all():
        raise ValueError('Require binary 0/1 labels and dot/line domains')
    source, target = direction.split('_to_')
    source_indices = np.flatnonzero(domains == source)
    test_indices = np.flatnonzero(domains == target)
    for name, idx in [('source', source_indices), ('target', test_indices)]:
        if len(idx) < 2 or np.unique(y[idx]).size < 2:
            raise InsufficientTrials(f'{name} {source if name == "source" else target}: missing domain or single-class label')
    n_train = len(source_indices) - int(np.ceil(test_size * len(source_indices)))
    if n_train < 2:
        raise InsufficientTrials('The source training subset is too small for two classes')
    rng = np.random.RandomState(random_state)
    splits = []
    for _ in range(n_splits):
        # Subsample the training domain directly: unused trials need not have
        # both labels, as they are never supplied to fit, score or model choice.
        train = resample(source_indices, replace=False, n_samples=n_train,
                         stratify=y[source_indices], random_state=rng)
        if np.unique(y[train]).size != 2:
            raise InsufficientTrials('A source training subset has only one class')
        unused = np.setdiff1d(source_indices, train, assume_unique=True)
        splits.append((train, unused))

    def fit_split(train):
        model = utils.make_fixed_logreg_classifier(
            random_state=random_state, c_value=c_value, max_iter=max_iter)
        decoder = SlidingEstimator(model, scoring='roc_auc', n_jobs=1, verbose=False)
        decoder.fit(X[train], y[train])
        return decoder.score(X[test_indices], y[test_indices])

    print(f'[FIT] {direction}: source={len(source_indices)}, target={len(test_indices)}, '
          f'train={n_train}, unused_source={len(source_indices)-n_train}, repeats={n_splits}', flush=True)
    test_scores = np.asarray(Parallel(n_jobs=n_jobs, prefer='threads')(
        delayed(fit_split)(train) for train, unused in splits))
    if not np.isfinite(test_scores).all():
        raise RuntimeError('Nonfinite decoder scores')
    return dict(scores_test_raw=test_scores,
                scores_test_mean=test_scores.mean(axis=0), times=times,
                train_indices=np.asarray([s[0] for s in splits]),
                unused_indices=np.asarray([s[1] for s in splits]),
                test_indices=test_indices, y=y.astype(int),
                train_fraction=1.-test_size, sampling_scheme='stratified_source_subsample')


def load_data_for_request(subject, request, project_root):
    """Use existing v2 reader with absolute paths, independent of shell cwd."""
    root = Path(project_root)
    behavior_dir = root / 'data' / 'behavior_for_behavior'
    sid = int(subject[3:])
    frame = utils.read_behavior(behavior_dir / CS.BEHAVIOR_FILENAME)
    sessions = utils.get_behavior_sessions_for_subject(frame, sid)
    behavior = utils.get_behavior_blocks_by_sessions(frame, sid, sessions)
    blocks = [behavior.loc[behavior['id_sess'].astype(str) == str(s)].copy() for s in sessions]
    eeg_sessions = utils.behavior_sessions_to_eeg_sessions(sessions)
    epochs, aligned = utils.read_selected_session_epochs(
        root / 'data' / 'clean_nondiscrete' / subject, request, blocks, eeg_sessions)
    w1 = None
    if request['decode_type'] == 'w1':
        fit = utils.read_fit_par(behavior_dir / CS.FIT_PAR_FILENAME)
        w1 = utils.get_subject_w1(fit, sid, model=CS.FIT_PAR_MODEL)
    return dict(subject=subject, epochs=epochs, beh_aligned=aligned, w1=w1,
                behavior_sessions=sessions, keep_sessions=eeg_sessions)


def _plot(result, path, title):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(result['times'], result['scores_test_mean'], color='black',
            label='Cross-task test')
    ax.axhline(.5, color='black', linestyle=':')
    ax.axvline(0, color='gray', linestyle=':')
    ax.set(xlabel='Time (s)', ylabel='ROC-AUC', title=title, ylim=(.45, .65))
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_subject(args):
    validate_parameters(args.n_splits, args.test_size, args.random_state, args.n_jobs,
                        args.c_value, args.max_iter)
    request = utils.resolve_decoding_request(args.subject, args.load_data, args.decode_type,
                                            args.decode_method)
    if args.decode_method != 'sliding' or args.decode_type not in ('acc1', 'acc2', 'w1'):
        raise ValueError('Use sliding and an explicit acc1/acc2/w1 label')
    core = f'{args.subject}_{args.load_data}_{args.decode_type}_{args.direction}_sliding'
    root = Path(args.project_root).resolve()
    out = root / 'results' / 'decoding_dot_line_cross_nondiscrete' / args.subject
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / f'{core}_status_nondiscrete.json'
    status = dict(sub=args.subject, load_data=args.load_data, decode_type=args.decode_type,
                  direction=args.direction, category=CATEGORY, status='running')

    def write_status(state, reason=''):
        status.update(status=state, reason=reason)
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding='utf-8')

    write_status('running')
    try:
        data = load_data_for_request(args.subject, request, root)
        epochs, behavior = data['epochs'], data['beh_aligned']
        domains = classify_domains(epochs, behavior, args.subject, args.load_data)
        y, _ = utils.select_sliding_label(behavior, request, data['w1'])
        result = run_cross_decoding(epochs.get_data(copy=False), y, domains, epochs.times,
            args.direction, n_splits=args.n_splits, test_size=args.test_size,
            random_state=args.random_state, n_jobs=args.n_jobs,
            c_value=args.c_value, max_iter=args.max_iter)
        source, target = args.direction.split('_to_')
        label_rule = 'abs1 >= subject_w1' if args.decode_type == 'w1' else args.decode_type
        meta = dict(analysis_kind=ANALYSIS_KIND, schema_version=3, category=CATEGORY, sub=args.subject,
            load_data=args.load_data, decode_type=args.decode_type, direction=args.direction,
            decode_method='sliding', task_stage='task2' if args.load_data == 's2' else 'task1',
            n_splits=args.n_splits, test_size=args.test_size, random_state=args.random_state,
            n_jobs=args.n_jobs, logreg_c=args.c_value, penalty='l1', solver='liblinear',
            class_weight='balanced', max_iter=args.max_iter,
            preprocessing_schema=request['preprocessing_schema'], baseline=request['baseline'],
            crop=request['crop'], actual_window=[epochs.times[0], epochs.times[-1]],
            resample_hz=request['resample_hz'], label_rule=label_rule,
            w1=float(data['w1']) if args.decode_type == 'w1' else np.nan,
            ch_names=np.asarray(epochs.ch_names, dtype=str),
            source_sessions=np.unique(behavior.loc[domains == source, '_eeg_session'].to_numpy(dtype=str)),
            target_sessions=np.unique(behavior.loc[domains == target, '_eeg_session'].to_numpy(dtype=str)))
        result = {**meta, **result}
        audit = behavior.copy().reset_index(drop=True)
        audit['domain'] = domains
        audit['label'] = y
        audit['domain_role'] = np.where(domains == source, 'source', 'target')
        audit['global_trial_index'] = np.arange(len(audit))
        for column in ('s1_code', 's2_code'):
            if column in epochs.metadata:
                audit[column] = epochs.metadata[column].to_numpy()
        np.savez_compressed(out / f'{core}_scores_nondiscrete.npz', **result)
        audit.to_csv(out / f'{core}_trials_nondiscrete.csv', index=False)
        _plot(result, root / 'figures' / 'decoding_dot_line_cross_nondiscrete' / args.subject / f'{core}_nondiscrete.png', core)
        write_status('complete')
        print(f'[SAVE] {out / (core + "_scores_nondiscrete.npz")}', flush=True)
        return result
    except InsufficientTrials as exc:
        write_status('skipped', str(exc))
        print(f'[SKIP] {core}: {exc}', flush=True)
        return None
    except Exception as exc:
        write_status('failed', f'{type(exc).__name__}: {exc}')
        raise


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subject', default=sub)
    parser.add_argument('--load-data', choices=('s1', 'r1', 's2'), default=load_data)
    parser.add_argument('--decode-type', choices=('acc1', 'acc2', 'w1'), default=decode_type)
    parser.add_argument('--direction', choices=DIRECTIONS, default=direction)
    parser.add_argument('--decode-method', choices=('sliding',), default=decode_method)
    parser.add_argument('--n-jobs', type=int, default=n_jobs)
    parser.add_argument('--n-splits', type=int, default=n_splits)
    parser.add_argument('--test-size', type=float, default=test_size,
                        help='Source fraction left unused per repetition (default .2); no validation')
    parser.add_argument('--random-state', type=int, default=random_state)
    parser.add_argument('--c-value', type=float, default=c_value)
    parser.add_argument('--max-iter', type=int, default=max_iter)
    parser.add_argument('--project-root', type=Path, default=PROJECT_ROOT)
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    print(f'[START] {args.subject} {args.load_data} {args.decode_type} {args.direction}', flush=True)
    return run_subject(args)


if __name__ == '__main__':
    main()
