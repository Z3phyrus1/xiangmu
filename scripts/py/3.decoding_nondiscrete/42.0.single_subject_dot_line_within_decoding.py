"""Within-subject w1 decoding separately inside Task1/Task2 dot/line trials.

Edit the variables below and run directly, or use the matching CLI options.
Each repetition trains on 80% and scores the disjoint 20% of one domain.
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
from sklearn.model_selection import StratifiedShuffleSplit

CATEGORY = 'nondiscrete'


def _load_local_dependencies():
    """Bind this category's modules without changing other imports in the process."""
    folder = Path(__file__).resolve().parent
    namespace = '_dot_line_within_' + CATEGORY + '_' + hashlib.sha256(str(folder).encode()).hexdigest()[:12]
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

# ===== Change these variables, or let 42.1 generate customized Python/shell =====
sub = 'sub18'
load_data = 's1'
decode_type = 'w1'
domain = 'dot'
decode_method = 'sliding'
n_jobs = 4
n_splits = 100
test_size = .2
random_state = 12345
c_value = 1.0
max_iter = 3000

ANALYSIS_KIND = 'dot_line_within_decoding'
DOMAINS = ('dot', 'line')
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


def run_within_decoding(X, y, domains, times, domain, *, n_splits=100,
                        test_size=.2, random_state=12345, n_jobs=4,
                        c_value=1., max_iter=3000):
    """Fit/score disjoint stratified subsets of the same selected domain.

    Saved train/test indices are local to the selected rows. selected_indices
    maps those rows back to the original loaded, behavior-aligned trial rows.
    """
    validate_parameters(n_splits, test_size, random_state, n_jobs, c_value, max_iter)
    X, y, domains, times = map(np.asarray, (X, y, domains, times))
    if domain not in DOMAINS:
        raise ValueError(f'Unknown domain: {domain}')
    if (X.ndim != 3 or X.shape[1] < 1 or y.shape != (len(X),)
            or domains.shape != y.shape or times.ndim != 1
            or X.shape[2] != len(times) or len(times) < 2 or np.any(np.diff(times) <= 0)
            or not np.isfinite(times).all() or not np.isfinite(X).all()):
        raise ValueError('Invalid X/y/domain/time shapes or nonfinite data')
    if not np.isin(y, [0, 1]).all() or not np.isin(domains, DOMAINS).all():
        raise ValueError('Require binary 0/1 labels and dot/line domains')
    selected_indices = np.flatnonzero(domains == domain)
    selected_X, selected_y = X[selected_indices], y[selected_indices].astype(int)
    if len(selected_y) < 2 or np.unique(selected_y).size != 2:
        raise InsufficientTrials(f'{domain}: missing domain or single-class label')
    splitter = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size,
                                      random_state=random_state)
    try:
        splits = list(splitter.split(selected_X, selected_y))
    except ValueError as exc:
        raise InsufficientTrials(f'{domain}: cannot form stratified train/test subsets: {exc}') from exc
    for train, test in splits:
        if np.unique(selected_y[train]).size != 2 or np.unique(selected_y[test]).size != 2:
            raise InsufficientTrials(f'{domain}: both training and test subsets must contain both classes')

    def fit_split(train, test):
        model = utils.make_fixed_logreg_classifier(
            random_state=random_state, c_value=c_value, max_iter=max_iter)
        decoder = SlidingEstimator(model, scoring='roc_auc', n_jobs=1, verbose=False)
        decoder.fit(selected_X[train], selected_y[train])
        return decoder.score(selected_X[test], selected_y[test])

    print(f'[FIT] {domain}: selected={len(selected_y)}, train={len(splits[0][0])}, '
          f'test={len(splits[0][1])}, repeats={n_splits}', flush=True)
    test_scores = np.asarray(Parallel(n_jobs=n_jobs, prefer='threads')(
        delayed(fit_split)(train, test) for train, test in splits))
    if test_scores.shape != (n_splits, len(times)) or not np.isfinite(test_scores).all():
        raise RuntimeError('Invalid or nonfinite decoder scores')
    train_indices = np.asarray([train for train, test in splits])
    test_indices = np.asarray([test for train, test in splits])
    return dict(scores_test_raw=test_scores, scores_test_mean=test_scores.mean(axis=0),
        times=times, train_indices=train_indices, test_indices=test_indices,
        train_labels=selected_y[train_indices], test_labels=selected_y[test_indices],
        y=selected_y, selected_indices=selected_indices, original_n_trials=len(X),
        n_selected=len(selected_y), train_fraction=1.-test_size,
        sampling_scheme='stratified_within_domain_shuffle_split')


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
    ax.plot(result['times'], result['scores_test_mean'], color='black')
    ax.axhline(.5, color='black', linestyle=':')
    ax.axvline(0, color='gray', linestyle=':')
    ax.set(xlabel='Time from stimulus onset (s)', ylabel='ROC AUC', title=title,
           xlim=(result['times'][0], result['times'][-1]))
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_subject(args):
    if not isinstance(args.subject, str) or re.fullmatch(r'sub\d+', args.subject) is None:
        raise ValueError('Invalid subject: require sub followed by digits')
    core = f'{args.subject}_{args.load_data}_{args.decode_type}_{args.domain}_sliding'
    root = Path(args.project_root).resolve()
    out = root / 'results' / f'decoding_dot_line_within_{CATEGORY}' / args.subject
    out.mkdir(parents=True, exist_ok=True)
    score_path = out / f'{core}_scores_{CATEGORY}.npz'
    audit_path = out / f'{core}_trials_{CATEGORY}.csv'
    figure_path = root / 'figures' / f'decoding_dot_line_within_{CATEGORY}' / args.subject / f'{core}_{CATEGORY}.png'
    status_path = out / f'{core}_status_{CATEGORY}.json'
    status = dict(schema_version=1, analysis_kind=ANALYSIS_KIND, sub=args.subject,
        load_data=args.load_data, decode_type=args.decode_type, domain=args.domain,
        category=CATEGORY, status='running')

    def write_status(state, reason=''):
        status.update(status=state, reason=reason)
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding='utf-8')

    def clear_artifacts():
        for path in (score_path, audit_path, figure_path):
            path.unlink(missing_ok=True)

    write_status('running')
    try:
        clear_artifacts()
        validate_parameters(args.n_splits, args.test_size, args.random_state, args.n_jobs,
                            args.c_value, args.max_iter)
        if (args.load_data not in ('s1', 's2') or args.decode_type != 'w1'
                or args.decode_method != 'sliding' or args.domain not in DOMAINS):
            raise ValueError('Use s1/s2, w1, dot/line and sliding for within-domain decoding')
        request = utils.resolve_decoding_request(args.subject, args.load_data, args.decode_type,
                                                args.decode_method)
        data = load_data_for_request(args.subject, request, root)
        epochs, behavior = data['epochs'], data['beh_aligned']
        domains = classify_domains(epochs, behavior, args.subject, args.load_data)
        y, _ = utils.select_sliding_label(behavior, request, data['w1'])
        result = run_within_decoding(epochs.get_data(copy=False), y, domains, epochs.times,
            args.domain, n_splits=args.n_splits, test_size=args.test_size,
            random_state=args.random_state, n_jobs=args.n_jobs,
            c_value=args.c_value, max_iter=args.max_iter)
        selected = result['selected_indices']
        code_column = 's2_code' if args.load_data == 's2' else 's1_code'
        meta = dict(schema_version=1, analysis_kind=ANALYSIS_KIND, category=CATEGORY,
            sub=args.subject, load_data=args.load_data, decode_type='w1', domain=args.domain,
            decode_method='sliding', task_stage='task2' if args.load_data == 's2' else 'task1',
            n_splits=args.n_splits, test_size=args.test_size, random_state=args.random_state,
            n_jobs=args.n_jobs, logreg_c=args.c_value, penalty='l1', solver='liblinear',
            class_weight='balanced', max_iter=args.max_iter,
            preprocessing_schema=request['preprocessing_schema'], baseline=request['baseline'],
            crop=request['crop'], actual_window=[epochs.times[0], epochs.times[-1]],
            resample_hz=request['resample_hz'], label_rule='abs1 >= subject_w1',
            w1=float(data['w1']), ch_names=np.asarray(epochs.ch_names, dtype=str),
            abs1=pd.to_numeric(behavior['abs1'], errors='raise').to_numpy(dtype=float)[selected],
            trial_codes=_integers(epochs.metadata[code_column], code_column)[selected],
            trial_keys=epochs.metadata['trial_key'].to_numpy(dtype=str)[selected],
            trial_sessions=behavior['_eeg_session'].to_numpy(dtype=str)[selected])
        result = {**meta, **result}
        audit = behavior.iloc[selected].copy().reset_index(drop=True)
        audit['domain'] = args.domain
        audit['label'] = result['y']
        audit['global_trial_index'] = selected
        audit['local_trial_index'] = np.arange(len(selected))
        for column in ('s1_code', 's2_code'):
            if column in epochs.metadata:
                audit[column] = epochs.metadata[column].to_numpy()[selected]
        np.savez_compressed(score_path, **result)
        audit.to_csv(audit_path, index=False)
        _plot(result, figure_path, core)
        write_status('complete')
        print(f'[SAVE] {score_path}', flush=True)
        return result
    except InsufficientTrials as exc:
        clear_artifacts()
        write_status('skipped', str(exc))
        print(f'[SKIP] {core}: {exc}', flush=True)
        return None
    except Exception as exc:
        clear_artifacts()
        write_status('failed', f'{type(exc).__name__}: {exc}')
        raise


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subject', default=sub)
    parser.add_argument('--load-data', choices=('s1', 's2'), default=load_data)
    parser.add_argument('--decode-type', choices=('w1',), default=decode_type)
    parser.add_argument('--domain', choices=DOMAINS, default=domain)
    parser.add_argument('--decode-method', choices=('sliding',), default=decode_method)
    parser.add_argument('--n-jobs', type=int, default=n_jobs)
    parser.add_argument('--n-splits', type=int, default=n_splits)
    parser.add_argument('--test-size', type=float, default=test_size,
                        help='Selected-domain test fraction per repetition; no validation or tuning')
    parser.add_argument('--random-state', type=int, default=random_state)
    parser.add_argument('--c-value', type=float, default=c_value)
    parser.add_argument('--max-iter', type=int, default=max_iter)
    parser.add_argument('--project-root', type=Path, default=PROJECT_ROOT)
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    print(f'[START] {args.subject} {args.load_data} {args.decode_type} {args.domain}', flush=True)
    return run_subject(args)


if __name__ == '__main__':
    main()

