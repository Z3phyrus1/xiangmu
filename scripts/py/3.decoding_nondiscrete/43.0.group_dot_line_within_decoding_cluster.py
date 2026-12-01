# -*- coding: utf-8 -*-
"""Group temporal cluster tests of four within-domain confidence AUC curves.

Average held-out test repeats within each subject first, then test against
.5. All training and test trials belong to the same selected dot/line domain.
Cluster correction is within each condition, not across all four conditions.
"""
import argparse
CATEGORY = 'nondiscrete'
import json
from pathlib import Path
import re
from zipfile import BadZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from group_plot_style import style_sliding_axis, save_sliding_figure, sliding_figure_path
import numpy as np
import pandas as pd
import utils
from scipy.stats import t
from mne.stats import permutation_cluster_1samp_test


PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_ROOT = PROJECT_ROOT / 'results' / 'decoding_dot_line_within_nondiscrete'
RESULT_ROOT = PROJECT_ROOT / 'results' / 'group_dot_line_within_nondiscrete'
FIGURE_ROOT = PROJECT_ROOT / 'figures' / 'group_dot_line_within_nondiscrete'
load_data = ('s1', 's2')
decode_type = ('w1',)
domain = ('dot', 'line')
N_PERMUTATIONS = 5000
ALPHA = .05
RANDOM_STATE = 12345
MIN_SUBJECTS = 3

IDENTITY_FIELDS = ('category', 'analysis_kind', 'schema_version', 'sub', 'load_data',
                   'decode_type', 'domain', 'decode_method', 'task_stage')
CONFIG_FIELDS = ('n_splits', 'test_size', 'train_fraction', 'sampling_scheme',
                 'random_state', 'logreg_c', 'penalty',
                 'solver', 'class_weight', 'max_iter', 'preprocessing_schema',
                 'baseline', 'crop', 'resample_hz', 'label_rule', 'ch_names')
REQUIRED_FIELDS = (*IDENTITY_FIELDS, *CONFIG_FIELDS, 'n_jobs', 'w1', 'times',
                   'scores_test_raw', 'scores_test_mean', 'train_indices', 'test_indices',
                   'selected_indices', 'original_n_trials', 'y', 'abs1', 'trial_codes',
                   'trial_keys', 'trial_sessions')


def scalar(values, key):
    value = np.asarray(values[key])
    if value.ndim != 0:
        raise ValueError(f'{key}: expected scalar, got {value.shape}')
    return value.item()


def condition_name(lock, target, task_domain):
    return f'{lock}_{target}_{task_domain}_sliding'


def _indices(value, name, ndim, n_trials):
    value = np.asarray(value)
    if (value.ndim != ndim or value.size == 0 or value.dtype.kind not in 'iu'
            or np.any(value < 0) or np.any(value >= n_trials)):
        raise ValueError(f'{name}: invalid trial indices')
    rows = value if ndim == 2 else value[None, :]
    if any(len(np.unique(row)) != len(row) for row in rows):
        raise ValueError(f'{name}: duplicate trial indices')
    return value


def load_subject(path, subject, lock, target, task_domain):
    """Reject cross-domain scores, leakage, stale label rules and wrong identities."""
    if lock not in ('s1', 's2') or target != 'w1' or task_domain not in ('dot', 'line'):
        raise ValueError('Require S1/S2, w1 and dot/line')
    path = Path(path)
    if (path.parent.name != subject or
            path.name != f'{subject}_{condition_name(lock, target, task_domain)}_scores_nondiscrete.npz'):
        raise ValueError('file/directory identity differs from requested condition')
    with np.load(path, allow_pickle=False) as archive:
        missing = sorted(set(REQUIRED_FIELDS).difference(archive.files))
        if missing:
            raise ValueError(f'missing fields: {missing}')
        d = {key: np.asarray(archive[key]) for key in REQUIRED_FIELDS}
        for key in ('train_labels', 'test_labels'):
            if key in archive:
                d[key] = np.asarray(archive[key])
    expected = dict(analysis_kind='dot_line_within_decoding', schema_version=1,
                    category=CATEGORY, sub=subject, load_data=lock, decode_type='w1',
                    domain=task_domain, decode_method='sliding',
                    task_stage='task1' if lock == 's1' else 'task2',
                    sampling_scheme='stratified_within_domain_shuffle_split',
                    label_rule='abs1 >= subject_w1', penalty='l1',
                    solver='liblinear', class_weight='balanced')
    for key, wanted in expected.items():
        if scalar(d, key) != wanted:
            raise ValueError(f'{key}: expected {wanted!r}')
    times = np.asarray(d['times'], float)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)
            or not np.allclose(np.diff(times), np.diff(times)[0], rtol=0, atol=1e-8)):
        raise ValueError('times: require a finite complete regularly sampled time axis')
    for key in ('n_splits', 'n_jobs', 'max_iter', 'original_n_trials'):
        value = scalar(d, key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f'{key}: expected positive integer')
    seed = scalar(d, 'random_state')
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError('random_state: invalid seed')
    splits = scalar(d, 'n_splits')
    for key in ('logreg_c', 'resample_hz'):
        if not np.isfinite(float(scalar(d, key))) or float(scalar(d, key)) <= 0:
            raise ValueError(f'{key}: expected finite positive number')
    fraction = float(scalar(d, 'test_size'))
    train_fraction = float(scalar(d, 'train_fraction'))
    if (not 0 < fraction < 1 or not np.isfinite(train_fraction)
            or not np.isclose(train_fraction, 1-fraction, rtol=0, atol=1e-12)):
        raise ValueError('train_fraction and test_size disagree')
    for key in ('baseline', 'crop'):
        value = np.asarray(d[key], float)
        if value.shape != (2,) or not np.isfinite(value).all() or value[0] >= value[1]:
            raise ValueError(f'{key}: invalid interval')
    if not isinstance(scalar(d, 'preprocessing_schema'), str) or not scalar(d, 'preprocessing_schema'):
        raise ValueError('Missing preprocessing_schema')
    channels = d['ch_names']
    if channels.ndim != 1 or not len(channels) or channels.dtype.kind not in 'US' or len(set(channels)) != len(channels):
        raise ValueError('ch_names: require nonempty unique channel names')
    raw, mean = np.asarray(d['scores_test_raw'], float), np.asarray(d['scores_test_mean'], float)
    if (raw.shape != (splits, len(times)) or not np.isfinite(raw).all()
            or np.any(raw < 0) or np.any(raw > 1) or mean.shape != times.shape
            or not np.allclose(mean, raw.mean(axis=0), rtol=1e-8, atol=1e-10)):
        raise ValueError('Held-out AUC arrays/mean are inconsistent')
    y, strength = d['y'], np.asarray(d['abs1'], float)
    w1 = float(scalar(d, 'w1'))
    if (y.ndim != 1 or not len(y) or not np.isin(y, [0, 1]).all()
            or strength.shape != y.shape or not np.isfinite(strength).all()
            or np.any(strength < 0) or not np.isfinite(w1)
            or not np.array_equal(y, (strength >= w1).astype(int))):
        raise ValueError('y must be high confidence abs1 >= subject_w1')
    selected = _indices(d['selected_indices'], 'selected_indices', 1, scalar(d, 'original_n_trials'))
    if len(selected) != len(y) or np.any(np.diff(selected) <= 0):
        raise ValueError('selected_indices must identify ordered selected-domain rows')
    codes, keys, sessions = d['trial_codes'], d['trial_keys'], d['trial_sessions']
    if (codes.shape != y.shape or codes.dtype.kind not in 'iu'
            or not np.isin(codes, (11, 12) if task_domain == 'dot' else (21, 22)).all()):
        raise ValueError('trial_codes: selected domain mismatch')
    if (keys.shape != y.shape or sessions.shape != y.shape or
            keys.dtype.kind not in 'US' or sessions.dtype.kind not in 'US'
            or len(set(keys)) != len(keys) or re.fullmatch(r'sub\d+', subject) is None):
        raise ValueError('Invalid/duplicate selected trial provenance')
    sid = int(subject[3:])
    for key, session in zip(keys, sessions):
        match = re.fullmatch(r'sess([1-9]\d*)', str(session))
        if not match or not str(key).startswith(f'{subject}:{session}:') or not re.search(r':\d+$', str(key)):
            raise ValueError('trial_keys/session identity mismatch')
        dot = (sid + int(match[1])) % 2 == 1
        if lock == 's2':
            dot = not dot
        if dot != (task_domain == 'dot'):
            raise ValueError('Domain conflicts with subject/session counterbalancing')
    train = _indices(d['train_indices'], 'train_indices', 2, len(y))
    test = _indices(d['test_indices'], 'test_indices', 2, len(y))
    n_test = int(np.ceil(fraction * len(y)))
    if train.shape != (splits, len(y)-n_test) or test.shape != (splits, n_test):
        raise ValueError('train/test dimensions differ from held-out split configuration')
    for tr, te in zip(train, test):
        if np.intersect1d(tr, te).size or not np.array_equal(np.union1d(tr, te), np.arange(len(y))):
            raise ValueError('train/test leakage or incomplete within-domain split')
        if np.unique(y[tr]).size != 2 or np.unique(y[te]).size != 2:
            raise ValueError('Train and held-out test must each contain both labels')
    for key, indices in (('train_labels', train), ('test_labels', test)):
        if key in d and not np.array_equal(d[key], y[indices]):
            raise ValueError(f'{key}: inconsistent index/label audit')
    return dict(subject=subject, path=str(path), times=times, test_curve=raw.mean(axis=0),
                config={key: d[key] for key in CONFIG_FIELDS},
                label_rule=scalar(d, 'label_rule'), confidence_polarity='high_ge')


def _configuration_difference(reference, candidate):
    for key in CONFIG_FIELDS:
        a, b = reference[key], candidate[key]
        if a.shape != b.shape:
            return key
        if a.dtype.kind in 'iuf' and b.dtype.kind in 'iuf':
            if not np.allclose(a, b, atol=1e-10, rtol=1e-8):
                return key
        elif not np.array_equal(a, b):
            return key
    return None


def collect_condition(input_root, lock, target, task_domain):
    """Collect one row per subject, with explicit absent and rejected lists."""
    root = Path(input_root)
    if not root.is_dir():
        raise FileNotFoundError(f'Input root does not exist: {root}')
    subjects, test, included, skipped, rejected = [], [], [], [], []
    reference = None
    folders = sorted((p for p in root.iterdir() if p.is_dir()
                      and re.fullmatch(r'sub\d+', p.name)), key=lambda p: int(p.name[3:]))
    for folder in folders:
        condition = condition_name(lock, target, task_domain)
        status_file = folder / f'{folder.name}_{condition}_status_nondiscrete.json'
        if status_file.is_file():
            try:
                status = json.loads(status_file.read_text(encoding='utf-8'))
                for key, wanted in dict(sub=folder.name, category=CATEGORY, load_data=lock,
                                        decode_type=target, domain=task_domain).items():
                    if status.get(key) != wanted:
                        raise ValueError(f'status JSON {key} differs from selected condition')
                if status.get('status') != 'complete':
                    rows = skipped if status.get('status') == 'skipped' else rejected
                    rows.append(dict(subject=folder.name, path=str(status_file),
                                     reason=str(status.get('reason', status.get('status', 'unknown status')))))
                    continue
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                rejected.append(dict(subject=folder.name, path=str(status_file),
                                     reason=f'invalid status JSON: {exc}'))
                continue
        files = sorted(folder.glob(f'*_{condition}_scores_nondiscrete.npz'))
        if not files:
            reason = 'missing selected-condition scores'
            status_file = folder / f'{folder.name}_{condition}_skipped_nondiscrete.json'
            if status_file.is_file():
                try:
                    reason = str(json.loads(status_file.read_text(encoding='utf-8')).get('reason', reason))
                except (OSError, ValueError, TypeError):
                    reason += '; unreadable skipped JSON'
            skipped.append(dict(subject=folder.name, path=str(status_file), reason=reason))
            continue
        if len(files) != 1:
            rejected.append(dict(subject=folder.name, path=str(folder), reason='duplicate condition result files'))
            continue
        try:
            item = load_subject(files[0], folder.name, lock, target, task_domain)
            if reference is not None:
                difference = _configuration_difference(reference['config'], item['config'])
                if difference:
                    raise ValueError(f'configuration differs from {reference["subject"]}: {difference}')
                if item['times'].shape != reference['times'].shape or not np.allclose(
                        item['times'], reference['times'], rtol=0, atol=1e-8):
                    raise ValueError('time axis differs from reference subject')
            else:
                reference = item
        except (ValueError, KeyError, OSError, EOFError, BadZipFile, TypeError, OverflowError) as exc:
            rejected.append(dict(subject=folder.name, path=str(files[0]), reason=str(exc)))
            continue
        subjects.append(item['subject'])
        test.append(item['test_curve'])
        included.append(dict(subject=item['subject'], path=item['path'], reason='included',
                             label_rule=item['label_rule'], confidence_polarity=item['confidence_polarity'],
                             positive_class=('high' if item['confidence_polarity']=='high_ge' else 'low') if target=='w1' else 1))
    n_times = 0 if reference is None else len(reference['times'])
    return dict(subjects=subjects, data=np.asarray(test).reshape(-1, n_times)
                if n_times else np.empty((0, 0)),
                times=np.array([]) if reference is None else reference['times'],
                config={} if reference is None else reference['config'],
                included=included, skipped=skipped, rejected=rejected)


def _finite_t(values):
    """Finite one-sample t, including all-chance or constant-above-chance data."""
    variance = np.var(values, axis=0, ddof=1)
    return np.mean(values, axis=0) / np.sqrt(
        np.maximum(variance, np.finfo(float).eps) / len(values))


def _analyze_condition(input_root, result_root, figure_root, lock, target, task_domain,
                      *, n_permutations=N_PERMUTATIONS, alpha=ALPHA,
                      random_state=RANDOM_STATE, min_subjects=MIN_SUBJECTS):
    if n_permutations < 2 or not 0 < alpha < 1 or min_subjects < 3:
        raise ValueError('Need >=2 permutations, 0<alpha<1, and >=3 subjects')
    data = collect_condition(input_root, lock, target, task_domain)
    condition = condition_name(lock, target, task_domain)
    out = Path(result_root) / condition
    out.mkdir(parents=True, exist_ok=True)
    for status in ('included', 'skipped', 'rejected'):
        pd.DataFrame(data[status], columns=['subject', 'path', 'reason']).to_csv(
            out / f'{status}_subjects_nondiscrete.csv', index=False)
    count = len(data['subjects'])
    if count < min_subjects:
        print(f'[SKIP] {condition}: n={count}, need {min_subjects}; see subject CSVs')
        return dict(status='skipped', n_subjects=count, **data)
    values, times = data['data'], data['times']
    threshold = float(t.ppf(1-alpha, count-1))
    if np.any(_finite_t(values-.5) > threshold):
        observed, clusters, p_values, h0 = permutation_cluster_1samp_test(
            values-.5, threshold=threshold, tail=1, n_permutations=n_permutations,
            seed=random_state, stat_fun=_finite_t, out_type='mask', n_jobs=1,
            verbose=False)
    else:
        observed, clusters, p_values, h0 = _finite_t(values-.5), [], np.array([]), np.array([])
    mask = np.zeros(len(times), dtype=bool)
    rows = []
    for number, (cluster, p_value) in enumerate(zip(clusters, p_values), start=1):
        selection = np.zeros(len(times), dtype=bool)
        selection[cluster] = True
        significant = bool(p_value < alpha)
        if significant:
            mask |= selection
        indices = np.flatnonzero(selection)
        rows.append(dict(cluster=number, start_s=times[indices[0]],
                         end_s=times[indices[-1]], n_timepoints=len(indices),
                         cluster_mass=float(observed[selection].sum()),
                         p_value=p_value, significant=significant))
    mean = values.mean(axis=0)
    sem = values.std(axis=0, ddof=1)/np.sqrt(count)
    pd.DataFrame(rows, columns=['cluster', 'start_s', 'end_s', 'n_timepoints',
                               'cluster_mass', 'p_value', 'significant']).to_csv(
        out / f'{condition}_clusters_nondiscrete.csv', index=False)
    pd.DataFrame(dict(time_s=times, test_mean_auc=mean, test_sem=sem,
                      T_obs=observed,
                      significant=mask)).to_csv(out / f'{condition}_timepoint_nondiscrete.csv', index=False)
    identity = dict(load_data=lock, decode_type=target, domain=task_domain,
                    decode_method='sliding', task_stage='task2' if lock == 's2' else 'task1')
    np.savez_compressed(out / f'{condition}_group_cluster_perm_nondiscrete.npz',
                        **identity, **data['config'], analysis_kind='dot_line_within_decoding',
                        schema_version=1, category=CATEGORY, subjects=np.asarray(data['subjects']), times=times,
                        n_subjects=count, test_subject_curves=values,
                        test_mean_auc=mean, test_sem=sem,
                        T_obs=observed,
                        cluster_p_values=p_values, H0=h0, significant_mask=mask,
                        cluster_threshold=threshold, chance_level=.5, tail=1,
                        n_permutations=n_permutations, permutation_seed=random_state,
                        alpha=alpha, statistical_unit='subject',
                        correction_scope='time points within one condition')
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(times, mean, color='black', label='Group mean ROC AUC')
    ax.fill_between(times, mean-sem, mean+sem, alpha=.2, color='steelblue')
    ax.axhline(.5, color='black', linestyle='--', linewidth=1)
    ax.axvline(0, color='black', linestyle='--', linewidth=1)
    # Axis-coordinate bars cannot stretch the AUC data limits.
    significant_label_used = False
    edges = np.r_[times[0] - (times[1]-times[0])/2,
                  (times[:-1]+times[1:])/2,
                  times[-1] + (times[-1]-times[-2])/2] if len(times) > 1 else np.array([times[0]-.005, times[0]+.005])
    for cluster, p_value in zip(clusters, p_values):
        if p_value < alpha:
            selection = np.zeros(len(times), dtype=bool)
            selection[cluster] = True
            indices = np.flatnonzero(selection)
            ax.hlines(.95, edges[indices[0]], edges[indices[-1]+1],
                      transform=ax.get_xaxis_transform(), color='gold', linewidth=5,
                      label='Cluster p < alpha' if not significant_label_used else None)
            significant_label_used = True
    lower, upper = min(.45, float((mean-sem).min())), max(.65, float((mean+sem).max()))
    padding = .02*(upper-lower)
    ax.set(xlabel='Time (s)', ylabel='ROC-AUC', title=condition,
           ylim=(lower-padding, upper+padding))
    ax.legend(loc='best')
    style_sliding_axis(ax, times, lock=lock, metric=ax.get_ylabel(), title=condition)
    fig.tight_layout()
    figure_dir = Path(figure_root) / condition
    figure_dir.mkdir(parents=True, exist_ok=True)
    save_sliding_figure(fig, figure_dir / f'{condition}_group_cluster_perm_nondiscrete.png', dpi=180)
    plt.close(fig)
    print(f'[DONE] {condition}: n={count}, significant clusters={sum(p_values < alpha)}')
    return dict(status='done', n_subjects=count, **data)


def analyze_condition(input_root, result_root, figure_root, lock, target, task_domain,
                      *, n_permutations=N_PERMUTATIONS, alpha=ALPHA,
                      random_state=RANDOM_STATE, min_subjects=MIN_SUBJECTS):
    """Invalidate this condition's derived artifacts before a fresh group run."""
    if (lock not in ('s1', 's2') or target not in ('w1',)
            or task_domain not in ('dot', 'line')):
        raise ValueError('Unknown group condition')
    if n_permutations < 2 or not 0 < alpha < 1 or min_subjects < 3:
        raise ValueError('Need >=2 permutations, 0<alpha<1, and >=3 subjects')
    condition = condition_name(lock, target, task_domain)
    out = Path(result_root) / condition
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / 'group_status_nondiscrete.json'
    status = dict(load_data=lock, decode_type=target, domain=task_domain, category=CATEGORY, status='running')

    def write_status(state, **extra):
        status.update(status=state, **extra)
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding='utf-8')

    write_status('running')
    # Only this script's exact derived files: notes and unrelated results survive.
    paths = [out / f'{condition}{suffix}' for suffix in
             ('_group_cluster_perm_nondiscrete.npz', '_clusters_nondiscrete.csv', '_timepoint_nondiscrete.csv')]
    paths += [out / f'{kind}_subjects_nondiscrete.csv' for kind in ('included', 'skipped', 'rejected')]
    figure_path = sliding_figure_path(
        Path(figure_root) / condition / f'{condition}_group_cluster_perm_nondiscrete.png')
    paths.append(figure_path)
    try:
        for path in paths:
            path.unlink(missing_ok=True)
        result = _analyze_condition(input_root, result_root, figure_root, lock, target,
            task_domain, n_permutations=n_permutations, alpha=alpha,
            random_state=random_state, min_subjects=min_subjects)
        write_status('complete' if result['status'] == 'done' else 'skipped',
                     n_subjects=result['n_subjects'])
        return result
    except Exception as exc:
        # A failed write/permutation cannot leave a completed archive or flat figure.
        for path in (out / f'{condition}_group_cluster_perm_nondiscrete.npz', figure_path):
            path.unlink(missing_ok=True)
        write_status('failed', reason=f'{type(exc).__name__}: {exc}')
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=INPUT_ROOT)
    parser.add_argument('--result-root', type=Path, default=RESULT_ROOT)
    parser.add_argument('--figure-root', type=Path, default=FIGURE_ROOT)
    parser.add_argument('--load-data', nargs='+', choices=('s1', 's2'), default=load_data)
    parser.add_argument('--decode-type', nargs='+', choices=('w1',), default=decode_type)
    parser.add_argument('--domain', nargs='+', choices=('dot', 'line'), default=domain)
    parser.add_argument('--n-permutations', type=int, default=N_PERMUTATIONS)
    parser.add_argument('--alpha', type=float, default=ALPHA)
    args = parser.parse_args(argv)
    def choices(value):
        return (value,) if isinstance(value, str) else tuple(value)
    for lock in choices(args.load_data):
        for target in choices(args.decode_type):
            for task_domain in choices(args.domain):
                analyze_condition(args.input_root, args.result_root, args.figure_root,
                                  lock, target, task_domain,
                                  n_permutations=args.n_permutations, alpha=args.alpha)


if __name__ == '__main__':
    main()


