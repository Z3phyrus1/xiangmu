"""Exploratory S1 150-300 ms -> S2 three-stage, cellwise channel delta ROC-AUC.

Fit source-only models, call real sklearn PFI at each target time, then average
importance (not EEG) within each stage. All windows are stop-exclusive.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import get_scorer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CATEGORY = 'nondiscrete'
SCHEMA = 'confidence-pfi-three-stage-v1'
FOLDER = Path(__file__).resolve().parent
PROJECT_ROOT = FOLDER.parents[2]
RESULT_ROOT = PROJECT_ROOT / 'results' / ('confidence_pfi_three_stage_' + CATEGORY)
SOURCE_TICKS = np.arange(15, 30)
TARGET_TICKS = np.arange(30)
WINDOWS = np.array([[0., .1], [.1, .2], [.2, .3]])
sub = 'sub18'
n_splits = 100
n_repeats = 20
n_jobs = 4
test_size = .2
random_state = 12345
c_value = 1.
max_iter = 3000


class InsufficientData(ValueError):
    def __init__(self, message, labels=None, trial_keys=None):
        super().__init__(message)
        self.labels = labels
        self.trial_keys = trial_keys


def json_text(value):
    def convert(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v).__name__)
    return json.dumps(value, default=convert, sort_keys=True, allow_nan=False)


def _hash(*arrays):
    h = hashlib.sha256()
    for value in arrays:
        a = np.ascontiguousarray(value)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _time_indices(times, ticks, name):
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or not np.isfinite(times).all()
            or len(times) < 2 or np.any(np.diff(times) <= 0)):
        raise ValueError(name + ': invalid time axis')
    grid = np.rint(times*100).astype(int)
    if not np.allclose(times, grid/100., atol=1e-8, rtol=0) or np.any(np.diff(grid) != 1):
        raise ValueError(name + ': require complete 100 Hz samples')
    selected = np.flatnonzero(np.isin(grid, ticks))
    if not np.array_equal(grid[selected], ticks):
        raise ValueError(name + ': missing requested samples')
    return selected


def _options(n_splits, n_repeats, n_jobs, test_size, random_state, c_value, max_iter):
    for name, value in [('n_splits', n_splits), ('n_repeats', n_repeats),
                        ('n_jobs', n_jobs), ('max_iter', max_iter), ('random_state', random_state)]:
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                or value < (0 if name == 'random_state' else 1)):
            raise ValueError(name + ': invalid integer')
    if random_state >= 2**32 or not 0 < test_size < 1 or not np.isfinite(c_value) or c_value <= 0:
        raise ValueError('Invalid fraction, seed or C')


def compute_importance(X_s1, X_s2, y, s1_times, s2_times, trial_keys, ch_names,
                       *, n_splits=100, n_repeats=20, n_jobs=4, test_size=.2,
                       random_state=12345, c_value=1., max_iter=3000, progress=False):
    _options(n_splits, n_repeats, n_jobs, test_size, random_state, c_value, max_iter)
    x, z, y = np.asarray(X_s1, float), np.asarray(X_s2, float), np.asarray(y)
    keys, names = np.asarray(trial_keys, dtype=str), np.asarray(ch_names, dtype=str)
    if (x.ndim != 3 or z.ndim != 3 or x.shape[:2] != z.shape[:2] or x.shape[1] < 1
            or y.shape != (len(x),) or keys.shape != y.shape
            or len(np.unique(keys)) != len(keys) or any(not k.strip() for k in keys)
            or names.shape != (x.shape[1],) or len(np.unique(names)) != len(names)
            or not np.isfinite(x).all() or not np.isfinite(z).all()
            or not np.isin(y, [0, 1]).all()
            or x.shape[2] != len(s1_times) or z.shape[2] != len(s2_times)):
        raise ValueError('Invalid or misaligned EEG, labels, trial keys or channels')
    source, target = _time_indices(s1_times, SOURCE_TICKS, 'S1'), _time_indices(s2_times, TARGET_TICKS, 'S2')
    if len(y) < 4 or np.unique(y).size != 2:
        raise InsufficientData('Need two classes and sufficient matched trials')
    try:
        splits = list(StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size,
                          random_state=random_state).split(np.arange(len(y)), y))
    except ValueError as exc:
        raise InsufficientData(str(exc)) from exc
    if any(np.unique(y[tr]).size != 2 or np.unique(y[te]).size != 2 for tr, te in splits):
        raise InsufficientData('S1 train and corresponding held-out S2 need two classes')
    seeds = np.random.RandomState(random_state).randint(0, 2**32-1, n_splits, dtype=np.uint32)
    channels = x.shape[1]
    cell = np.empty((n_splits, 15, 30, channels))
    baseline = np.empty((n_splits, 15, 30))
    window_raw = np.zeros((n_splits, 3, channels, n_repeats))
    means, scales, coefficients = [np.empty((n_splits, 15, channels)) for _ in range(3)]
    intercepts = np.empty((n_splits, 15))
    iterations = np.empty((n_splits, 15), dtype=int)
    warning_records = []
    scorer = get_scorer('roc_auc')
    for fold, (tr, te) in enumerate(splits):
        for i, ti in enumerate(source):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=float(c_value),
                penalty='l1', solver='liblinear', class_weight='balanced',
                random_state=int(random_state), max_iter=int(max_iter)))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                model.fit(x[tr, :, ti], y[tr])
            warning_records.extend(dict(fold=fold, source_index=i, message=str(w.message)) for w in caught)
            means[fold, i], scales[fold, i] = model[0].mean_, model[0].scale_
            coefficients[fold, i], intercepts[fold, i] = model[1].coef_[0], model[1].intercept_[0]
            iterations[fold, i] = np.max(model[1].n_iter_)
            for j, tj in enumerate(target):
                baseline[fold, i, j] = scorer(model, z[te, :, tj], y[te])
                importance = permutation_importance(model, z[te, :, tj], y[te],
                    scoring='roc_auc', n_repeats=n_repeats, random_state=int(seeds[fold]), n_jobs=n_jobs)
                cell[fold, i, j] = importance.importances_mean
                window_raw[fold, j//10] += importance.importances / 150.
            if progress:
                print(f'[PFI] CV {fold+1}/{n_splits}, S1 model {i+1}/15 completed', flush=True)
    if (not np.isfinite(cell).all() or not np.isfinite(baseline).all()
            or np.any((baseline < 0) | (baseline > 1))):
        raise RuntimeError('Invalid PFI output')
    return dict(schema=SCHEMA, category=CATEGORY, status='done',
        train_lock='s1', test_lock='s2', target='w1', label_definition='abs1 >= sub2.w1',
        source_window=np.array([.15, .3]), target_windows=WINDOWS,
        source_times=np.asarray(s1_times)[source], target_times=np.asarray(s2_times)[target],
        windows_stop_exclusive=True, feature_definition='channel at one S2 time; average delta AUC after cellwise PFI',
        cell_importance=cell, baseline_auc=baseline, window_repeats=window_raw,
        subject_importance=window_raw.mean(axis=(0, 3)),
        train_indices=np.stack([tr for tr, te in splits]), test_indices=np.stack([te for tr, te in splits]),
        labels=y.astype(int), trial_keys=keys, ch_names=names, shuffle_seeds=seeds,
        scaler_means=means, scaler_scales=scales, coefficients=coefficients, intercepts=intercepts,
        n_iter=iterations, convergence_warnings_json=json_text(warning_records),
        n_splits=n_splits, n_repeats=n_repeats, n_jobs=n_jobs, test_size=test_size,
        random_state=random_state, c_value=c_value, max_iter=max_iter,
        input_sha256=_hash(x, z, y, keys, names, s1_times, s2_times),
        model_config_json=json_text(dict(C=c_value, penalty='l1', solver='liblinear',
            class_weight='balanced', max_iter=max_iter, scaler='StandardScaler', seed=random_state)))


@contextmanager
def _input_modules(project_root):
    names = ('common_settings', 'eeg_baseline', 'utils', 'analysis_layout',
             'temporal_inputs', 'cross_generalization_inputs')
    saved = {name: sys.modules.get(name) for name in names}
    modules = {}
    namespace = '_stage_pfi_' + CATEGORY + '_' + hashlib.sha256(str(FOLDER).encode()).hexdigest()[:10]
    try:
        for name in names:
            spec = importlib.util.spec_from_file_location(namespace+'_'+name, FOLDER/(name+'.py'))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = sys.modules[name] = mod
            spec.loader.exec_module(mod)
            modules[name] = mod
        cs = modules['common_settings']
        if Path(cs.CLEAN_EEG_ROOT).name != 'clean_'+CATEGORY or modules['temporal_inputs'].CATEGORY != CATEGORY:
            raise ValueError('Wrong category dependencies')
        cs.CLEAN_EEG_ROOT = str(Path(project_root)/'data'/('clean_'+CATEGORY))
        cs.BEHAVIOR_DIR = str(Path(project_root)/'data'/'behavior_for_behavior')
        yield modules['cross_generalization_inputs']
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


def load_subject_data(subject, project_root=PROJECT_ROOT):
    with _input_modules(project_root) as adapter:
        spec = adapter.condition_catalog(['standard'], train_locks=['s1'], test_locks=['s2'], targets=['w1'])[0]
        try:
            d = adapter.load_condition(subject, spec, cache={})
        except adapter.InsufficientCondition as exc:
            raise InsufficientData(str(exc), labels=np.array([],dtype=int),
                                   trial_keys=np.array([],dtype=str)) from exc
        left, right = d['train_epochs'], d['test_epochs']
        if left.ch_names != right.ch_names or d['label_definition'] != 'abs1 >= sub2.w1':
            raise ValueError('Channel order or confidence label mismatch')
        preproc = {side: {key: d[side+'_metadata'].get(key) for key in
                   ('baseline', 'baseline_applied', 'crop', 'resample_hz', 'preprocessing_schema')}
                   for side in ('train', 'test')}
        return dict(X_s1=left.get_data(), X_s2=right.get_data(), y=d['labels'],
            s1_times=left.times, s2_times=right.times, trial_keys=d['trial_keys'],
            ch_names=np.asarray(left.ch_names), ch_pos=np.array([c['loc'][:3] for c in left.info['chs']]),
            preprocessing_json=json_text(preproc), metadata_json=json_text(d['metadata']),
            trial_indices=d['trial_indices'])


def subject_path(root, subject, category=CATEGORY):
    return Path(root)/subject/f'{subject}_s1_to_s2_w1_pfi_stages_{category}.npz'


def atomic_save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.'+path.name,suffix='.pending',delete=False) as f:
            temp=Path(f.name)
            np.savez_compressed(f, **payload)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def atomic_json(path, payload):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,
                                         prefix='.'+path.name,delete=False) as f:
            temp=Path(f.name)
            f.write(json_text(payload))
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


@contextmanager
def input_lock(parent, wait=False):
    """OS lock shared by subject publication and joint report generation.

    Released by the OS on process exit; the small lock file may remain.
    Source fitting happens outside the lock, so subjects still run in parallel.
    """
    parent=Path(parent)
    parent.mkdir(parents=True,exist_ok=True)
    handle=(parent/'.confidence_pfi_group.lock').open('a+b')
    acquired=False
    deadline=time.monotonic()+(600 if wait else 0)
    try:
        if os.name=='nt' and handle.seek(0,2)==0:
            handle.write(b'0'); handle.flush()
        while True:
            try:
                handle.seek(0)
                if os.name=='nt':
                    import msvcrt
                    msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                acquired=True
                break
            except OSError as exc:
                if not wait or time.monotonic()>=deadline:
                    raise RuntimeError('PFI group/input lock is busy; finish group generation before updating subjects') from exc
                time.sleep(.1)
        yield
    finally:
        if acquired:
            handle.seek(0)
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_UN)
        handle.close()


def _invalidate_group(project_root, subject):
    name='group_confidence_pfi_three_stage_discrete_vs_nondiscrete'
    out=Path(project_root)/'results'/name
    state_path=out/'status.json'
    if not state_path.is_file():
        return
    state=json.loads(state_path.read_text(encoding='utf-8'))
    if state.get('schema')!='confidence-pfi-three-stage-category-comparison-v1':
        return
    state.update(status='stale',reason=f'{CATEGORY}/{subject} computation started')
    atomic_json(state_path,state)
    archive=out/'comparison.npz'
    if archive.is_file():
        with np.load(archive,allow_pickle=False) as f:
            values={k:f[k] for k in f.files}
        values['status']='stale'
        atomic_save(archive,values)
    for suffix in ('png','pdf'):
        (Path(project_root)/'figures'/name/('confidence_pfi_stage_comparison.'+suffix)).unlink(missing_ok=True)


def run_subject(subject, result_root=RESULT_ROOT, project_root=PROJECT_ROOT, overwrite=False, **settings):
    if re.fullmatch(r'sub\d+', subject) is None:
        raise ValueError('Use a subject name such as sub18')
    path = subject_path(result_root, subject)
    if path.exists() and not overwrite:
        raise FileExistsError(f'Already exists: {path}; use --overwrite to recompute')
    defaults=dict(n_splits=n_splits,n_repeats=n_repeats,n_jobs=n_jobs,test_size=test_size,
                  random_state=random_state,c_value=c_value,max_iter=max_iter)
    defaults.update(settings)
    _options(**defaults)
    state = dict(schema=SCHEMA, category=CATEGORY, subject=subject, status='pending',**defaults)
    with input_lock(Path(result_root).parent,wait=True):
        _invalidate_group(project_root,subject)
        atomic_save(path, state)
    try:
        d = load_subject_data(subject, project_root)
        state.update(labels=d['y'],trial_keys=d['trial_keys'])
        computed = compute_importance(**{k: d[k] for k in
            ('X_s1','X_s2','y','s1_times','s2_times','trial_keys','ch_names')}, progress=True, **settings)
        state.update(computed, subject=subject, ch_pos=d['ch_pos'],
            preprocessing_json=d['preprocessing_json'], metadata_json=d['metadata_json'],
            trial_indices=d['trial_indices'])
        with input_lock(Path(result_root).parent,wait=True):
            _invalidate_group(project_root,subject)
            atomic_save(path, state)
        print('[SAVE] '+str(path), flush=True)
        return state
    except InsufficientData as exc:
        state.update(status='skipped', reason=str(exc))
        if exc.labels is not None:
            state.update(labels=exc.labels,trial_keys=exc.trial_keys)
        with input_lock(Path(result_root).parent,wait=True):
            atomic_save(path, state)
        print('[SKIP] '+subject+': '+str(exc), flush=True)
        return state
    except BaseException as exc:
        state.update(status='error', reason=type(exc).__name__+': '+str(exc))
        with input_lock(Path(result_root).parent,wait=True):
            atomic_save(path, state)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subject', default=sub)
    parser.add_argument('--result-root', type=Path, default=RESULT_ROOT)
    parser.add_argument('--project-root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--overwrite', action='store_true')
    for name, default in [('n-splits',n_splits), ('n-repeats',n_repeats), ('n-jobs',n_jobs),
                          ('random-state',random_state), ('max-iter',max_iter)]:
        parser.add_argument('--'+name, type=int, default=default)
    parser.add_argument('--test-size', type=float, default=test_size)
    parser.add_argument('--c-value', type=float, default=c_value)
    a = parser.parse_args(argv)
    options = {k: getattr(a,k) for k in ('n_splits','n_repeats','n_jobs','test_size','random_state','c_value','max_iter')}
    _options(**options)
    return run_subject(a.subject, a.result_root, a.project_root, a.overwrite, **options)


if __name__ == '__main__':
    main()
