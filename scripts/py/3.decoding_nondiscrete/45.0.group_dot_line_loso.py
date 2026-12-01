"""Equal-person LOSO AUC with conditional heldout target-label inference.

For one direction, every target trial is disjoint from the source training data
of every fold. Models and target decision margins stay fixed. Labels shuffle
within heldout person/session, synchronously over time; fitted models are never
refitted and overlapping training sets are not treated as independent sign flips.
Correction covers the full time axis of each category/lock/direction separately.
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, t
from sklearn.metrics import roc_auc_score

CATEGORY = 'nondiscrete'
PROJECT_ROOT = Path(__file__).resolve().parents[3]
N_PERMUTATIONS = 5000
SEED = 12345
ALPHA = .05
GROUP_SCHEMA = 'dot-line-loso-group-v1'
DIRECTIONS = ('dot_to_line', 'line_to_dot')
_CORE = None


def load_core():
    """Load this category's engine without a generic-module import collision."""
    global _CORE
    if _CORE is None:
        path = Path(__file__).resolve().with_name('44.0.cross_subject_dot_line_loso.py')
        spec = importlib.util.spec_from_file_location('_dot_line_loso_group_core_' + CATEGORY, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if module.CATEGORY != CATEGORY:
            raise ValueError('Category/core mismatch')
        _CORE = module
    return _CORE


def auc_from_ranks(ranks, labels):
    """Mann-Whitney AUC; average ranks handle ties, labels may be batched."""
    ranks, labels = np.asarray(ranks, float), np.asarray(labels)
    if (ranks.ndim != 2 or labels.ndim not in (1, 2) or labels.shape[-1] != ranks.shape[0]
            or not np.isfinite(ranks).all() or not np.isin(labels, [0, 1]).all()):
        raise ValueError('Invalid ranks/labels')
    positives = labels.sum(axis=-1).astype(float)
    negatives = ranks.shape[0] - positives
    if np.any(positives == 0) or np.any(negatives == 0):
        raise ValueError('AUC requires both target classes')
    numerator = np.matmul(labels.astype(float), ranks) - (positives * (positives + 1) / 2)[..., None]
    return numerator / (positives * negatives)[..., None]


def permute_within_sessions(labels, sessions, rng, session_indices=None):
    """Return one label vector shared by every time sample of the heldout fold."""
    labels, sessions = np.asarray(labels), np.asarray(sessions)
    if labels.ndim != 1 or sessions.shape != labels.shape:
        raise ValueError('Misaligned permutation sessions')
    shuffled = labels.copy()
    if session_indices is None:
        session_indices = [np.flatnonzero(sessions == session) for session in np.unique(sessions)]
    for indices in session_indices:
        shuffled[indices] = rng.permutation(labels[indices])
    return shuffled


def group_t(scores):
    """Same mean(AUC-.5)/SE statistic for observations and label permutations."""
    scores = np.asarray(scores, float)
    if scores.ndim not in (2, 3) or scores.shape[-2] < 2 or not np.isfinite(scores).all():
        raise ValueError('Need at least two finite heldout AUC time courses')
    centered = scores - .5
    mean = centered.mean(axis=-2)
    se = centered.std(axis=-2, ddof=1) / np.sqrt(scores.shape[-2])
    with np.errstate(divide='ignore', invalid='ignore'):
        statistic = mean / se
    return np.where((se == 0) & (mean == 0), 0., statistic)


def positive_clusters(statistic, threshold):
    """Half-open intervals and positive cluster mass on contiguous time samples."""
    statistic = np.asarray(statistic, float)
    if statistic.ndim != 1 or np.isnan(statistic).any() or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('Invalid cluster statistic/threshold')
    active = statistic > threshold
    edges = np.diff(np.r_[False, active, False].astype(int))
    return [(int(start), int(stop), float(statistic[start:stop].sum()))
            for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def conditional_cluster_test(folds, n_permutations=N_PERMUTATIONS, seed=SEED, alpha=ALPHA):
    """Conditional label null with empirical maximum-mass correction over time.

    The Student t quantile is only the cluster-forming rule. All reported cluster
    probabilities come from target-label permutations, including the +1 correction.
    SD is descriptive person-to-person spread; it is not a confidence interval.
    """
    if (isinstance(n_permutations, (bool, np.bool_))
            or not isinstance(n_permutations, (int, np.integer)) or n_permutations < 1
            or isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer))
            or not 0 <= seed < 2**32 or not np.isfinite(alpha) or not 0 < alpha < 1):
        raise ValueError('Invalid permutation count, seed or alpha')
    if len(folds) < 2:
        raise ValueError('Need at least two valid heldout subjects for group inference')
    ranks, labels, sessions, blocks, scores, n_times = [], [], [], [], [], None
    for fold in folds:
        decision = np.asarray(fold['target_decision'], float)
        y, sess = np.asarray(fold['target_y']), np.asarray(fold['target_sessions'])
        if (decision.ndim != 2 or decision.shape[0] != len(y) or decision.shape[1] < 1
                or y.ndim != 1 or sess.shape != y.shape or not np.isfinite(decision).all()
                or sess.dtype.kind not in 'US' or np.any(sess == '')
                or not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2
                or (n_times is not None and decision.shape[1] != n_times)):
            raise ValueError('Invalid target margins/labels/sessions')
        n_times = decision.shape[1]
        ranks.append(rankdata(decision, axis=0, method='average'))
        labels.append(y)
        sessions.append(sess)
        blocks.append([np.flatnonzero(sess == session) for session in np.unique(sess)])
        scores.append(auc_from_ranks(ranks[-1], y))
    scores = np.asarray(scores)
    observed = group_t(scores)
    threshold = float(t.ppf(.95, len(folds) - 1))
    clusters = positive_clusters(observed, threshold)
    rng = np.random.RandomState(seed)
    null_max = np.zeros(n_permutations)
    # Small batches bound memory while evaluating rank sums with matrix products.
    for start in range(0, n_permutations, 128):
        count = min(128, n_permutations - start)
        permuted_scores = np.empty((count, len(folds), n_times))
        for index, (rank, y, sess, indices) in enumerate(zip(ranks, labels, sessions, blocks)):
            shuffled = np.asarray([permute_within_sessions(y, sess, rng, indices) for _ in range(count)])
            permuted_scores[:, index] = auc_from_ranks(rank, shuffled)
        for offset, statistic in enumerate(group_t(permuted_scores)):
            masses = positive_clusters(statistic, threshold)
            null_max[start + offset] = max((mass for _, _, mass in masses), default=0.)
    probabilities = np.asarray([(1 + np.count_nonzero(null_max >= mass)) / (n_permutations + 1.)
                                for _, _, mass in clusters])
    significant = np.zeros(n_times, bool)
    time_p = np.ones(n_times)
    for (start, stop, _), probability in zip(clusters, probabilities):
        time_p[start:stop] = probability
        if probability < alpha:
            significant[start:stop] = True
    return dict(scores=scores, mean_auc=scores.mean(axis=0), sd_auc=scores.std(axis=0, ddof=1),
        t_observed=observed, cluster_threshold=threshold,
        cluster_starts=np.asarray([start for start, _, _ in clusters], int),
        cluster_stops=np.asarray([stop for _, stop, _ in clusters], int),
        cluster_masses=np.asarray([mass for _, _, mass in clusters]), cluster_p_values=probabilities,
        null_max_cluster_mass=null_max, significant_mask=significant, cluster_p_at_time=time_p)


def _scalar(bundle, key):
    if key not in bundle or np.asarray(bundle[key]).shape != ():
        raise ValueError('Missing/non-scalar fold metadata: ' + key)
    return np.asarray(bundle[key]).item()


def _equal(actual, expected, name):
    if not np.array_equal(actual, expected):
        raise ValueError('Fold/cache audit mismatch: ' + name)


def _load_cache_metadata(manifest, core):
    """SHA256 was checked by read_cohort; never decompress the large X array."""
    records = {}
    fields = ('schema', 'category', 'subject', 'lock', 'decode_type', 'preprocessing_json',
              'input_fingerprint', 'y', 'domains', 'sessions', 'trial_keys', 'times', 'ch_names', 'abs1', 'w1')
    for subject in manifest['subjects']:
        entry = manifest['subject_files'][subject]
        with np.load(manifest['_path'].parent / entry['file'], allow_pickle=False) as saved:
            if 'X' not in saved.files or any(key not in saved.files for key in fields):
                raise ValueError('Missing cache metadata: ' + subject)
            record = {key: saved[key] for key in fields}
        for key, expected in [('schema', core.INPUT_SCHEMA), ('category', CATEGORY), ('subject', subject),
                ('lock', manifest['lock']), ('decode_type', 'w1'),
                ('preprocessing_json', core._json(manifest['preprocessing'])),
                ('input_fingerprint', entry['input_fingerprint'])]:
            if _scalar(record, key) != expected:
                raise ValueError('Cache identity mismatch: ' + key)
        y = record['y']
        if y.ndim != 1 or not len(y) or not np.isin(y, [0, 1]).all():
            raise ValueError('Invalid cached labels')
        for key in ('domains', 'sessions', 'trial_keys'):
            values = record[key]
            if values.shape != y.shape or values.dtype.kind not in 'US' or np.any(values == ''):
                raise ValueError('Invalid cached ' + key)
        if (set(record['domains']) != {'dot', 'line'} or len(np.unique(record['trial_keys'])) != len(y)
                or any(not key.startswith(subject + ':') for key in record['trial_keys'])
                or record['abs1'].shape != y.shape or not np.isfinite(record['abs1']).all()
                or record['w1'].shape != () or not np.isfinite(record['w1'])
                or not np.array_equal(y, (record['abs1'] >= record['w1']).astype(int))):
            raise ValueError('Invalid cached trial identity/domain/w1 labels')
        _equal(record['times'], manifest['times'], 'cache times')
        _equal(record['ch_names'], manifest['ch_names'], 'cache channels')
        records[subject] = record
    keys = np.concatenate([r['trial_keys'] for r in records.values()])
    if len(np.unique(keys)) != len(keys):
        raise ValueError('Overlapping cached trial identities')
    return records


def collect_folds(project_root, lock, direction, core=None, manifest=None, records=None):
    """Require every frozen cohort member's status and auditable fold artifact."""
    core = core or load_core()
    if lock not in ('s1', 's2') or direction not in DIRECTIONS:
        raise ValueError('Invalid LOSO group condition')
    manifest = manifest or core.read_cohort(core.cohort_path(project_root, lock), verify_files=True)
    if manifest['category'] != CATEGORY or manifest['lock'] != lock:
        raise ValueError('Group/cohort condition mismatch')
    records = records or _load_cache_metadata(manifest, core)
    source, target = direction.split('_to_')
    subjects, folds, included, skipped, rows = manifest['subjects'], [], [], [], []
    all_target = set(np.concatenate([records[s]['trial_keys'][records[s]['domains'] == target]
                                    for s in subjects]))
    for subject in subjects:
        path = core.fold_path(project_root, subject, lock, direction)
        status_path = path.with_name(path.stem.replace('_scores_', '_status_') + '.json')
        if not path.is_file() or not status_path.is_file():
            raise FileNotFoundError('Missing frozen-cohort fold or status: ' + str(path))
        state = json.loads(status_path.read_text(encoding='utf-8'))
        expected_identity = dict(schema=core.FOLD_SCHEMA, category=CATEGORY, sub=subject, load_data=lock,
                                 decode_type='w1', direction=direction, cohort_id=manifest['cohort_id'])
        if state.get('status') not in ('done', 'skipped'):
            raise ValueError('Fold status is not completed: {}: {}'.format(subject, state.get('status')))
        if any(state.get(key) != value for key, value in expected_identity.items()):
            raise ValueError('Fold status/cohort identity mismatch: ' + subject)
        with np.load(path, allow_pickle=False) as saved:
            fold = {key: saved[key] for key in saved.files}
        identities = dict(expected_identity, schema_version=core.FOLD_SCHEMA, analysis_kind=core.ANALYSIS_KIND,
            lock=lock, decode_method='sliding', cohort_file=str(manifest['_path']),
            model_config_json=core._json(manifest['model_config']),
            preprocessing_json=core._json(manifest['preprocessing']),
            input_sha256_json=core._json({s: manifest['subject_files'][s]['sha256'] for s in subjects}),
            status=state['status'], reason=state.get('reason'))
        for key, expected in identities.items():
            if _scalar(fold, key) != expected:
                raise ValueError('Fold/cohort metadata mismatch: {} {}'.format(subject, key))
        _equal(fold.get('cohort_subjects'), subjects, 'cohort subjects')
        _equal(fold.get('times'), manifest['times'], 'times')
        _equal(fold.get('ch_names'), manifest['ch_names'], 'channels')
        target_indices = np.flatnonzero(records[subject]['domains'] == target)
        train_subjects = [s for s in subjects if s != subject]
        train_indices = {s: np.flatnonzero(records[s]['domains'] == source) for s in train_subjects}
        _equal(fold.get('target_indices'), target_indices, 'target indices')
        for key, cached in [('target_y', 'y'), ('target_sessions', 'sessions'), ('target_trial_keys', 'trial_keys')]:
            _equal(fold.get(key), records[subject][cached][target_indices], key)
        _equal(fold.get('train_subjects'), train_subjects, 'all other train subjects')
        _equal(fold.get('train_indices'), np.concatenate([train_indices[s] for s in train_subjects]), 'train indices')
        _equal(fold.get('train_trial_subjects'), np.concatenate([np.repeat(s, len(train_indices[s]))
                                                               for s in train_subjects]), 'train trial subjects')
        for key, cached in [('train_y', 'y'), ('train_trial_keys', 'trial_keys')]:
            _equal(fold.get(key), np.concatenate([records[s][cached][train_indices[s]] for s in train_subjects]), key)
        if subject in fold['train_subjects'] or all_target.intersection(fold['train_trial_keys']):
            raise ValueError('Target trials overlap source fitting data')
        decision, score = np.asarray(fold.get('target_decision')), np.asarray(fold.get('scores_test_mean'))
        if decision.shape != (len(target_indices), len(manifest['times'])) or score.shape != (len(manifest['times']),):
            raise ValueError('Invalid fold score/margin dimensions')
        skip_reason = ''
        for name, y in [('target', fold['target_y']), ('pooled source', fold['train_y'])]:
            if np.unique(y).size < 2:
                skip_reason = name + ': single-class label'
                break
        if state['status'] == 'skipped':
            if not skip_reason or _scalar(fold, 'reason') != skip_reason or not np.isnan(decision).all() or not np.isnan(score).all():
                raise ValueError('Invalid single-class skip audit: ' + subject)
            skipped.append(subject)
        else:
            if skip_reason or _scalar(fold, 'reason') != '' or not np.isfinite(decision).all() or not np.isfinite(score).all():
                raise ValueError('Invalid successful fold: ' + subject)
            recomputed = np.asarray([roc_auc_score(fold['target_y'], decision[:, index])
                                     for index in range(decision.shape[1])])
            if not np.allclose(score, recomputed, rtol=0, atol=1e-12):
                raise ValueError('Saved target AUC disagrees with decision margins: ' + subject)
            folds.append(fold)
            included.append(subject)
        rows.append(dict(subject=subject, status=state['status'], reason=state['reason'],
            n_target=len(target_indices), n_source=len(fold['train_y']), cohort_id=manifest['cohort_id'],
            fold_file=str(path), status_file=str(status_path)))
    return dict(manifest=manifest, folds=folds, included_subjects=included, skipped_subjects=skipped,
                audit_rows=rows, times=np.asarray(manifest['times']))


def _csv(path, fieldnames, rows):
    with Path(path).open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_group(project_root, lock, direction, collected, result, n_permutations, seed, alpha):
    """Write numerical/audit outputs and a descriptive mean +/- SD figure."""
    root = Path(project_root)
    condition = '{}_w1_{}_sliding_loso'.format(lock, direction)
    output = root / 'results' / ('group_dot_line_loso_' + CATEGORY) / condition
    figures = root / 'figures' / ('group_dot_line_loso_' + CATEGORY) / condition
    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    manifest, times = collected['manifest'], collected['times']
    metadata = dict(schema=GROUP_SCHEMA, category=CATEGORY, load_data=lock, decode_type='w1', direction=direction,
        cohort_id=manifest['cohort_id'], cohort_file=str(manifest['_path']),
        included_subjects=collected['included_subjects'], skipped_subjects=collected['skipped_subjects'],
        n_permutations=n_permutations, seed=seed, alpha=alpha, chance=.5,
        averaging='equal_person_auc', spread='sample_sd_descriptive_not_confidence_interval',
        null='fixed_model_target_labels_within_heldout_subject_session_synchronous_over_time',
        statistic='mean(AUC-0.5)/sample_SE_same_for_observed_and_permutations',
        cluster_forming_rule='t.ppf(0.95,N-1), one-sided positive, contiguous time samples, sum(t)',
        cluster_p='(1 + count(null_max_mass >= observed_mass))/(B+1)',
        correction_family='one category x lock x direction, full time axis',
        model_config=manifest['model_config'], preprocessing=manifest['preprocessing'],
        category_difference_inference=False)
    core = load_core()
    core._atomic(output / 'group.npz', dict(result, times=times,
        included_subjects=np.asarray(collected['included_subjects']), skipped_subjects=np.asarray(collected['skipped_subjects']),
        metadata_json=core._json(metadata)), npz=True)
    core._atomic(output / 'metadata.json', metadata)
    fields = ['subject', 'status', 'reason', 'n_target', 'n_source', 'cohort_id', 'fold_file', 'status_file']
    _csv(output / 'included.csv', fields, [row for row in collected['audit_rows'] if row['status'] == 'done'])
    _csv(output / 'skipped.csv', fields, [row for row in collected['audit_rows'] if row['status'] == 'skipped'])
    _csv(output / 'fold_audit.csv', fields, collected['audit_rows'])
    clusters = []
    for i, (start, stop, mass, probability) in enumerate(zip(result['cluster_starts'], result['cluster_stops'],
            result['cluster_masses'], result['cluster_p_values'])):
        clusters.append(dict(cluster=i + 1, start_index=start, stop_index_exclusive=stop,
            start_s=times[start], end_s=times[stop - 1], mass=mass, p_corrected=probability,
            significant=bool(probability < alpha)))
    _csv(output / 'clusters.csv', ['cluster', 'start_index', 'stop_index_exclusive', 'start_s', 'end_s',
                                  'mass', 'p_corrected', 'significant'], clusters)
    _csv(output / 'timepoint.csv', ['time_s', 'n_subjects', 'mean_auc', 'sd_auc', 't_observed',
                                   'cluster_p_corrected', 'significant'],
        [dict(time_s=time, n_subjects=len(collected['folds']), mean_auc=result['mean_auc'][i],
              sd_auc=result['sd_auc'][i], t_observed=result['t_observed'][i],
              cluster_p_corrected=result['cluster_p_at_time'][i], significant=bool(result['significant_mask'][i]))
         for i, time in enumerate(times)])
    plot_group(figures, lock, direction, times, result, alpha)
    print('[GROUP] {}: {} included, {} skipped; {}'.format(condition, len(collected['folds']),
          len(collected['skipped_subjects']), output), flush=True)
    return output


def plot_group(figure_dir, lock, direction, times, result, alpha):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style_path = Path(__file__).resolve().with_name('group_plot_style.py')
    spec = importlib.util.spec_from_file_location('_loso_plot_style_' + CATEGORY, style_path)
    style = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(style)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    mean, sd = result['mean_auc'], result['sd_auc']
    color = '#236b9c' if CATEGORY == 'discrete' else '#d98224'
    ax.fill_between(times, mean - sd, mean + sd, color=color, alpha=.18, label='Between-person SD')
    ax.plot(times, mean, color=color, linewidth=2,
            linestyle='-' if CATEGORY == 'discrete' else '--', label='Mean heldout AUC')
    ax.axhline(.5, color='0.45', linestyle='--', linewidth=1)
    ax.axvline(0, color='0.65', linewidth=.8)
    first_cluster = True
    sample_edges = np.r_[times[0], (times[:-1] + times[1:]) / 2, times[-1]]
    top = max(.5, float(np.max(mean + sd)))
    bottom = min(.5, float(np.min(mean - sd)))
    bar_height = top + max((top - bottom) * .05, .003)
    for start, stop, probability in zip(result['cluster_starts'], result['cluster_stops'], result['cluster_p_values']):
        if probability < alpha:
            # The upper bar marks a corrected temporal cluster, not a pointwise test.
            label = 'Corrected cluster p < {:g}'.format(alpha) if first_cluster else None
            ax.plot([sample_edges[start], sample_edges[stop]], [bar_height, bar_height],
                    color='gold' if CATEGORY == 'discrete' else 'red', linewidth=4,
                    solid_capstyle='butt', label=label)
            first_cluster = False
    ax.set_title('{} | {} | {} | other subjects to heldout'.format(CATEGORY, lock.upper(), direction.replace('_', ' ')))
    ax.set_ylabel('ROC AUC')
    style.style_sliding_axis(ax, times, lock=lock, metric='ROC AUC')
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        style.save_sliding_figure(fig, Path(figure_dir) / ('group.' + suffix), dpi=180, bbox_inches='tight')
    plt.close(fig)


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--load-data', nargs='+', choices=('s1', 's2'), default=['s1', 's2'])
    parser.add_argument('--decode-type', choices=('w1',), default='w1')
    parser.add_argument('--direction', nargs='+', choices=DIRECTIONS, default=list(DIRECTIONS))
    parser.add_argument('--n-permutations', type=int, default=N_PERMUTATIONS)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--alpha', type=float, default=ALPHA)
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    core, outputs = load_core(), []
    for lock in args.load_data:
        manifest = core.read_cohort(core.cohort_path(args.project_root, lock), verify_files=True)
        records = _load_cache_metadata(manifest, core)
        for direction in args.direction:
            collected = collect_folds(args.project_root, lock, direction, core=core, manifest=manifest, records=records)
            result = conditional_cluster_test(collected['folds'], args.n_permutations, args.seed, args.alpha)
            outputs.append(save_group(args.project_root, lock, direction, collected, result,
                                       args.n_permutations, args.seed, args.alpha))
    return outputs


if __name__ == '__main__':
    main()
