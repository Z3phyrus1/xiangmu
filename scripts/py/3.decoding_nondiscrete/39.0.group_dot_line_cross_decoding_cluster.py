# -*- coding: utf-8 -*-
"""Group temporal cluster tests of within-subject dot/line transfer AUC.

Average transfer/test repeats within each subject first, then test against
.5. Unused source trials are never scored. Cluster correction is within
one condition's time axis, not across locks, labels, or directions.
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
INPUT_ROOT = PROJECT_ROOT / 'results' / 'decoding_dot_line_cross_nondiscrete'
RESULT_ROOT = PROJECT_ROOT / 'results' / 'group_dot_line_cross_nondiscrete'
FIGURE_ROOT = PROJECT_ROOT / 'figures' / 'group_dot_line_cross_nondiscrete'
load_data = ('s1', 's2')
decode_type = ('acc1', 'acc2', 'w1')
direction = ('dot_to_line', 'line_to_dot')
N_PERMUTATIONS = 5000
ALPHA = .05
RANDOM_STATE = 12345
MIN_SUBJECTS = 3

IDENTITY_FIELDS = ('category', 'analysis_kind', 'schema_version', 'sub', 'load_data',
                   'decode_type', 'direction', 'decode_method', 'task_stage')
CONFIG_FIELDS = ('n_splits', 'test_size', 'train_fraction', 'sampling_scheme',
                 'random_state', 'logreg_c', 'penalty',
                 'solver', 'class_weight', 'max_iter', 'preprocessing_schema',
                 'baseline', 'crop', 'resample_hz', 'label_rule', 'ch_names')
REQUIRED_FIELDS = (*IDENTITY_FIELDS, *CONFIG_FIELDS, 'n_jobs', 'w1', 'times',
                   'scores_test_raw', 'scores_test_mean',
                   'source_sessions', 'target_sessions', 'train_indices',
                   'unused_indices', 'test_indices', 'y')


def scalar(values, key):
    value = np.asarray(values[key])
    if value.ndim != 0:
        raise ValueError(f'{key}: expected scalar, got {value.shape}')
    return value.item()


def condition_name(lock, target, transfer):
    return f'{lock}_{target}_{transfer}_sliding'


def _indices(value, name, ndim, n_trials):
    value = np.asarray(value)
    if (value.ndim != ndim or value.size == 0 or value.dtype.kind not in 'iu'
            or np.any(value < 0) or np.any(value >= n_trials)):
        raise ValueError(f'{name}: invalid trial indices')
    rows = value if ndim == 2 else value[None, :]
    if any(len(np.unique(row)) != len(row) for row in rows):
        raise ValueError(f'{name}: duplicate trial indices')
    return value


def load_subject(path, subject, lock, target, transfer):
    """Validate one complete selected-condition archive; return subject curves."""
    path = Path(path)
    expected_name = f'{subject}_{condition_name(lock, target, transfer)}_scores_nondiscrete.npz'
    if path.parent.name != subject or path.name != expected_name:
        raise ValueError('file/directory identity differs from requested subject/condition')
    with np.load(path, allow_pickle=False) as archive:
        missing = sorted(set(REQUIRED_FIELDS).difference(archive.files))
        if missing:
            raise ValueError(f'missing fields: {missing}')
        d = {key: np.asarray(archive[key]) for key in REQUIRED_FIELDS}
    expected = dict(analysis_kind='dot_line_cross_decoding', schema_version=3, category=CATEGORY,
                    sub=subject, load_data=lock, decode_type=target,
                    direction=transfer, decode_method='sliding',
                    task_stage='task2' if lock == 's2' else 'task1')
    for key, wanted in expected.items():
        if scalar(d, key) != wanted:
            raise ValueError(f'{key}: differs from requested identity {wanted!r}')
    times = np.asarray(d['times'], dtype=float)
    if (times.ndim != 1 or times.size < 1 or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError('times: expected finite strictly increasing 1D axis')
    splits = scalar(d, 'n_splits')
    if isinstance(splits, bool) or not isinstance(splits, int) or splits < 1:
        raise ValueError('n_splits must be a positive integer')
    raw = np.asarray(d['scores_test_raw'], dtype=float)
    mean = np.asarray(d['scores_test_mean'], dtype=float)
    if (raw.shape != (splits, len(times)) or not np.isfinite(raw).all()
            or np.any(raw < 0) or np.any(raw > 1)):
        raise ValueError('scores_test_raw: invalid shape or AUC outside [0,1]')
    if mean.shape != times.shape or not np.allclose(
            mean, raw.mean(axis=0), rtol=1e-8, atol=1e-10):
        raise ValueError('scores_test_mean: does not match raw repeat average')
    for key in ('logreg_c', 'resample_hz'):
        if not np.isfinite(float(scalar(d, key))) or float(scalar(d, key)) <= 0:
            raise ValueError(f'{key}: expected positive finite value')
    test_size = float(scalar(d, 'test_size'))
    if not 0 < test_size < 1:
        raise ValueError('test_size must be between zero and one')
    train_fraction = float(scalar(d, 'train_fraction'))
    if (not np.isfinite(train_fraction) or not 0 < train_fraction < 1
            or not np.isclose(train_fraction, 1-test_size, rtol=0, atol=1e-12)):
        raise ValueError('train_fraction must equal 1-test_size')
    if scalar(d, 'sampling_scheme') != 'stratified_source_subsample':
        raise ValueError('sampling_scheme: expected stratified_source_subsample')
    seed = scalar(d, 'random_state')
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError('random_state must be a valid integer seed')
    original_rule = scalar(d, 'label_rule')
    confidence_polarity = utils.confidence_rule_polarity(original_rule) if target == 'w1' else None
    if target != 'w1' and original_rule != target:
        raise ValueError(f'label_rule: expected {target!r}')
    for key, wanted in dict(penalty='l1', solver='liblinear', class_weight='balanced').items():
        if scalar(d, key) != wanted:
            raise ValueError(f'{key}: expected {wanted!r}')
    for key in ('max_iter', 'n_jobs'):
        value = scalar(d, key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f'{key}: expected positive integer')
    for key in ('baseline', 'crop'):
        value = np.asarray(d[key], dtype=float)
        if value.shape != (2,) or not np.isfinite(value).all() or value[0] >= value[1]:
            raise ValueError(f'{key}: invalid interval')
    channels = d['ch_names']
    if (channels.ndim != 1 or len(channels) == 0 or channels.dtype.kind not in 'US'
            or len(np.unique(channels)) != len(channels)):
        raise ValueError('ch_names: expected unique channel names')
    for key in ('source_sessions', 'target_sessions'):
        value = d[key]
        if (value.ndim != 1 or value.size == 0 or value.dtype.kind not in 'US'
                or len(np.unique(value)) != len(value)):
            raise ValueError(f'{key}: expected nonempty unique sessions')
    if set(d['source_sessions']).intersection(d['target_sessions']):
        raise ValueError('source and target sessions overlap')
    w1 = float(scalar(d, 'w1'))
    if target == 'w1' and not np.isfinite(w1):
        raise ValueError('w1: missing subject threshold')
    if target != 'w1' and not np.isnan(w1):
        raise ValueError('w1 must be NaN for an accuracy target')
    y = d['y']
    if y.ndim != 1 or y.size < 1 or not np.isin(y, [0, 1]).all():
        raise ValueError('y: expected binary trial labels')
    train = _indices(d['train_indices'], 'train_indices', 2, len(y))
    unused = _indices(d['unused_indices'], 'unused_indices', 2, len(y))
    test = _indices(d['test_indices'], 'test_indices', 1, len(y))
    if train.shape[0] != splits or unused.shape[0] != splits:
        raise ValueError('trial indices: repeat count differs from n_splits')
    source = np.union1d(train[0], unused[0])
    # Equivalent to floor(train_fraction * N), without .2/.8 roundoff.
    if train.shape[1] != len(source) - int(np.ceil(test_size * len(source))):
        raise ValueError('train_indices: training count differs from train_fraction')
    if not np.array_equal(np.union1d(source, test), np.arange(len(y))):
        raise ValueError('trial indices: source/test do not cover all trials')
    for tr, un in zip(train, unused):
        if (np.intersect1d(tr, un).size or np.intersect1d(tr, test).size
                or np.intersect1d(un, test).size
                or not np.array_equal(np.union1d(tr, un), source)):
            raise ValueError('trial indices: overlapping/changing source and target domains')
        if len(np.unique(y[tr])) != 2:
            raise ValueError('trial indices: training requires both labels')
    if len(np.unique(y[test])) != 2:
        raise ValueError('trial indices: test requires both labels')
    config = {key: d[key] for key in CONFIG_FIELDS}
    if target == 'w1':
        config['label_rule'] = np.asarray(utils.confidence_auc_partition_rule(original_rule))
    return dict(subject=subject, path=str(path), times=times,
                test_curve=d['scores_test_raw'].mean(axis=0), config=config,
                label_rule=original_rule, confidence_polarity=confidence_polarity)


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


def collect_condition(input_root, lock, target, transfer):
    """Collect one row per subject, with explicit absent and rejected lists."""
    root = Path(input_root)
    if not root.is_dir():
        raise FileNotFoundError(f'Input root does not exist: {root}')
    subjects, test, included, skipped, rejected = [], [], [], [], []
    reference = None
    folders = sorted((p for p in root.iterdir() if p.is_dir()
                      and re.fullmatch(r'sub\d+', p.name)), key=lambda p: int(p.name[3:]))
    for folder in folders:
        condition = condition_name(lock, target, transfer)
        status_file = folder / f'{folder.name}_{condition}_status_nondiscrete.json'
        if status_file.is_file():
            try:
                status = json.loads(status_file.read_text(encoding='utf-8'))
                for key, wanted in dict(sub=folder.name, category=CATEGORY, load_data=lock,
                                        decode_type=target, direction=transfer).items():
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
            item = load_subject(files[0], folder.name, lock, target, transfer)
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
    return dict(subjects=subjects, test_curves=np.asarray(test).reshape(-1, n_times)
                if n_times else np.empty((0, 0)),
                times=np.array([]) if reference is None else reference['times'],
                config={} if reference is None else reference['config'],
                included=included, skipped=skipped, rejected=rejected)


def _finite_t(values):
    """Finite one-sample t, including all-chance or constant-above-chance data."""
    variance = np.var(values, axis=0, ddof=1)
    return np.mean(values, axis=0) / np.sqrt(
        np.maximum(variance, np.finfo(float).eps) / len(values))


def _analyze_condition(input_root, result_root, figure_root, lock, target, transfer,
                      *, n_permutations=N_PERMUTATIONS, alpha=ALPHA,
                      random_state=RANDOM_STATE, min_subjects=MIN_SUBJECTS):
    if n_permutations < 2 or not 0 < alpha < 1 or min_subjects < 3:
        raise ValueError('Need >=2 permutations, 0<alpha<1, and >=3 subjects')
    data = collect_condition(input_root, lock, target, transfer)
    condition = condition_name(lock, target, transfer)
    out = Path(result_root) / condition
    out.mkdir(parents=True, exist_ok=True)
    for status in ('included', 'skipped', 'rejected'):
        pd.DataFrame(data[status], columns=['subject', 'path', 'reason']).to_csv(
            out / f'{status}_subjects_nondiscrete.csv', index=False)
    count = len(data['subjects'])
    if count < min_subjects:
        print(f'[SKIP] {condition}: n={count}, need {min_subjects}; see subject CSVs')
        return dict(status='skipped', n_subjects=count, **data)
    values, times = data['test_curves'], data['times']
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
    identity = dict(load_data=lock, decode_type=target, direction=transfer,
                    decode_method='sliding', task_stage='task2' if lock == 's2' else 'task1')
    np.savez_compressed(out / f'{condition}_group_cluster_perm_nondiscrete.npz',
                        **identity, **data['config'], analysis_kind='dot_line_cross_decoding',
                        schema_version=3, category=CATEGORY, subjects=np.asarray(data['subjects']), times=times,
                        n_subjects=count, test_subject_curves=values,
                        test_mean_auc=mean, test_sem=sem,
                        T_obs=observed,
                        cluster_p_values=p_values, H0=h0, significant_mask=mask,
                        cluster_threshold=threshold, chance_level=.5, tail=1,
                        n_permutations=n_permutations, permutation_seed=random_state,
                        alpha=alpha, statistical_unit='subject',
                        correction_scope='time points within one condition')
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(times, mean, color='black', label=f'Cross-domain test (n={count})')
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
    ax.set(xlabel='Time (s)', ylabel='ROC-AUC', title=condition, ylim=(.45, .65))
    ax.legend(loc='best')
    style_sliding_axis(ax, times, lock=lock, metric=ax.get_ylabel(), title=condition)
    fig.tight_layout()
    figure_dir = Path(figure_root) / condition
    figure_dir.mkdir(parents=True, exist_ok=True)
    save_sliding_figure(fig, figure_dir / f'{condition}_group_cluster_perm_nondiscrete.png', dpi=180)
    plt.close(fig)
    print(f'[DONE] {condition}: n={count}, significant clusters={sum(p_values < alpha)}')
    return dict(status='done', n_subjects=count, **data)


def analyze_condition(input_root, result_root, figure_root, lock, target, transfer,
                      *, n_permutations=N_PERMUTATIONS, alpha=ALPHA,
                      random_state=RANDOM_STATE, min_subjects=MIN_SUBJECTS):
    """Invalidate this condition's derived artifacts before a fresh group run."""
    if (lock not in ('s1', 'r1', 's2') or target not in ('acc1', 'acc2', 'w1')
            or transfer not in ('dot_to_line', 'line_to_dot')):
        raise ValueError('Unknown group condition')
    if n_permutations < 2 or not 0 < alpha < 1 or min_subjects < 3:
        raise ValueError('Need >=2 permutations, 0<alpha<1, and >=3 subjects')
    condition = condition_name(lock, target, transfer)
    out = Path(result_root) / condition
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / 'group_status_nondiscrete.json'
    status = dict(load_data=lock, decode_type=target, direction=transfer, category=CATEGORY, status='running')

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
            transfer, n_permutations=n_permutations, alpha=alpha,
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
    parser.add_argument('--load-data', nargs='+', choices=('s1', 'r1', 's2'), default=load_data)
    parser.add_argument('--decode-type', nargs='+', choices=('acc1', 'acc2', 'w1'), default=decode_type)
    parser.add_argument('--direction', nargs='+', choices=('dot_to_line', 'line_to_dot'), default=direction)
    parser.add_argument('--n-permutations', type=int, default=N_PERMUTATIONS)
    parser.add_argument('--alpha', type=float, default=ALPHA)
    args = parser.parse_args(argv)
    def choices(value):
        return (value,) if isinstance(value, str) else tuple(value)
    for lock in choices(args.load_data):
        for target in choices(args.decode_type):
            for transfer in choices(args.direction):
                analyze_condition(args.input_root, args.result_root, args.figure_root,
                                  lock, target, transfer,
                                  n_permutations=args.n_permutations, alpha=args.alpha)


if __name__ == '__main__':
    main()
