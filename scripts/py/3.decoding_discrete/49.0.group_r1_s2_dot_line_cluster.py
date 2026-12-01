"""Separate group analyses of dot R1 -> line S2 and line R1 -> dot S2.

Each direction is tested across subjects, with one upper-tail 2D cluster test
per direction and Bonferroni correction across the two directions. Directions
are never averaged. An artifact enters statistics only when its current complete
status, content hash, core validation and cohort configuration all agree.
The complete R1 [-500,300) ms by S2 [-420,300) ms grid is tested, including
negative S2 times and all cells with physical-time overlap.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from zipfile import BadZipFile

import numpy as np


CATEGORY = 'discrete'
SCHEMA = 'r1-s2-dot-line-directional-full-window-v3'
GROUP_SCHEMA = 'r1-s2-dot-line-directional-full-window-group-v3'
CONDITION = 'r1_to_s2_w1_dot_line_generalization'
DIRECTIONS = ('dot_to_line', 'line_to_dot')
TRAIN_WINDOW = (-.5, .3)
TEST_WINDOW = (-.42, .3)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_STEM = CONDITION + '_group_cluster_perm_discrete'
MIN_SUBJECTS = 3
N_PERMUTATIONS = 5000
ALPHA = .05
CLUSTER_FORMING_P = .05
RANDOM_STATE = 12345
N_JOBS = 1
_CORE = None
_TEMPORAL = None


def _load_sibling(filename, module_name):
    folder = Path(__file__).resolve().parent
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location(module_name, folder / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_core():
    global _CORE
    if _CORE is None:
        _CORE = _load_sibling('48.0.single_subject_r1_s2_dot_line.py',
                              '_r1_s2_dot_line_discrete_core')
        if (_CORE.SCHEMA != SCHEMA or _CORE.CONDITION != CONDITION
                or tuple(_CORE.DIRECTIONS) != DIRECTIONS
                or tuple(_CORE.TRAIN_WINDOW) != TRAIN_WINDOW
                or tuple(_CORE.TEST_WINDOW) != TEST_WINDOW):
            raise ValueError('Core schema/condition/direction mismatch')
    return _CORE


def load_temporal():
    global _TEMPORAL
    if _TEMPORAL is None:
        _TEMPORAL = _load_sibling('temporal_group.py',
                                  '_r1_s2_dot_line_discrete_temporal_group')
    return _TEMPORAL


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _subject_list(subjects):
    if not isinstance(subjects, (list, tuple)):
        raise ValueError('subjects must be a list')
    if any(not isinstance(value, str) or re.fullmatch(r'sub[0-9]+', value) is None
           for value in subjects):
        raise ValueError('Subjects must use sub<number> identifiers')
    if len(set(subjects)) != len(subjects):
        raise ValueError('Duplicate subject identifiers')
    return sorted(subjects, key=lambda subject: (int(subject[3:]), subject))


def resolve_subjects(input_root, subjects=None, cohort=None):
    """Use an explicit cohort, or discover only subject status/archive folders."""
    if subjects is not None and cohort is not None:
        raise ValueError('Use either subjects or cohort, not both')
    if cohort is not None:
        payload = json.loads(Path(cohort).read_text(encoding='utf-8-sig'))
        subjects = payload.get('subjects') if isinstance(payload, dict) else payload
    if subjects is not None:
        return _subject_list(subjects)
    found = []
    for folder in Path(input_root).glob('sub*'):
        if (folder.is_dir() and re.fullmatch(r'sub[0-9]+', folder.name)
                and any((folder / (folder.name + '_' + CONDITION + suffix)).exists()
                        for suffix in ('_scores_discrete.npz', '_status_discrete.json'))):
            found.append(folder.name)
    return _subject_list(found)


def _canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _load_complete(path, subject, status):
    if not path.is_file():
        raise ValueError('Complete status has no score archive')
    expected_hash = status.get('archive_sha256')
    if (not isinstance(expected_hash, str)
            or re.fullmatch(r'[0-9a-f]{64}', expected_hash) is None):
        raise ValueError('Complete status lacks a valid archive_sha256')
    if _sha256(path) != expected_hash:
        raise ValueError('Archive SHA256 differs from current complete status')
    core = load_core()
    if path.name != core.archive_name(subject):
        raise ValueError('Archive name differs from core subject identity')
    # Keep ownership of the handle here: NumPy 1.x can leak its own file handle
    # when opening a malformed ZIP, which also prevents exclusion on Windows.
    with path.open('rb') as stream:
        with np.load(stream, allow_pickle=False) as archive:
            bundle = {key: np.asarray(archive[key]) for key in archive.files}
    core.validate_archive(bundle, subject=subject)
    if _sha256(path) != expected_hash:
        raise ValueError('Archive changed during validation')
    status_path = path.parent / core.status_name(subject)
    latest_status = json.loads(status_path.read_text(encoding='utf-8-sig'))
    if latest_status != status:
        raise ValueError('Current status changed during archive validation')
    config = json.loads(np.asarray(bundle['meta_json']).item())
    # Use the validated per-direction repeat means. Repeats never become
    # independent observations, and a missing direction never gets a fallback.
    directions = np.asarray(bundle['scores_direction_mean'], float)
    return dict(subject=subject, path=str(path), config=config,
                train_times=np.asarray(bundle['train_times'], float),
                test_times=np.asarray(bundle['test_times'], float),
                ch_names=np.asarray(bundle['ch_names']),
                ch_types=np.asarray(bundle['ch_types']),
                direction_matrices=directions,
                data_fingerprint=str(np.asarray(bundle['data_fingerprint']).item()),
                archive_sha256=expected_hash)


def _configuration_difference(reference, candidate):
    if _canonical_json(reference['config']) != _canonical_json(candidate['config']):
        return 'meta_json configuration'
    for name in ('train_times', 'test_times', 'ch_names', 'ch_types'):
        if not np.array_equal(reference[name], candidate[name]):
            return name
    return None


def collect_subjects(input_root, subjects=None, cohort=None):
    """Audit each requested person, preserving skipped versus invalid inputs."""
    requested = resolve_subjects(input_root, subjects, cohort)
    included, skipped, rejected, records, reference = [], [], [], [], None
    for subject in requested:
        folder = Path(input_root) / subject
        archive_path = folder / (subject + '_' + CONDITION + '_scores_discrete.npz')
        status_path = folder / (subject + '_' + CONDITION + '_status_discrete.json')
        row = dict(subject=subject, file=str(archive_path), status='', reason='')
        try:
            if not status_path.is_file():
                raise ValueError('Missing current status JSON')
            status = json.loads(status_path.read_text(encoding='utf-8-sig'))
            if not isinstance(status, dict):
                raise ValueError('Status JSON must be an object')
            if status.get('schema') != SCHEMA or status.get('subject') != subject:
                raise ValueError('Status schema/subject identity mismatch')
            row['status'] = str(status.get('status', ''))
            if row['status'] == 'skipped':
                reason = status.get('reason', '')
                if (not isinstance(reason, str) or not reason.strip()
                        or re.search(r'class|stratif|label|trial|split', reason,
                                     flags=re.I) is None):
                    raise ValueError('Skipped status lacks a class/split failure reason')
                row['reason'] = reason
                skipped.append(row)
                continue
            if row['status'] != 'complete':
                raise ValueError('Status is not complete: ' + row['status'])
            record = _load_complete(archive_path, subject, status)
            if reference is not None:
                difference = _configuration_difference(reference, record)
                if difference:
                    raise ValueError('Incompatible cohort ' + difference)
            else:
                reference = record
            records.append(record)
            included.append(dict(row, archive_sha256=record['archive_sha256'],
                                 data_fingerprint=record['data_fingerprint']))
        except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile) as exc:
            rejected.append(dict(row, reason=str(exc)))
    shape = ((len(reference['train_times']), len(reference['test_times']))
             if reference is not None else (0, 0))
    return dict(subjects=[record['subject'] for record in records], requested=requested,
                direction_matrices=(np.stack([record['direction_matrices'] for record in records])
                                    if records else np.empty((0, 2) + shape)),
                train_times=(reference['train_times'] if reference else np.array([], float)),
                test_times=(reference['test_times'] if reference else np.array([], float)),
                ch_names=(reference['ch_names'] if reference else np.array([], dtype='U1')),
                ch_types=(reference['ch_types'] if reference else np.array([], dtype='U1')),
                config=(reference['config'] if reference else None),
                included=included, skipped=skipped, rejected=rejected)


def _write_csv(path, rows, columns):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _plot_edges(times, stop):
    """Samples are starts of bins in the specified stop-exclusive window."""
    return np.r_[np.asarray(times, float), stop]


def _outline_segments(mask, train_times, test_times):
    """Cell perimeter also represents clusters that cover the entire grid."""
    x_edges, y_edges = _plot_edges(test_times, TEST_WINDOW[1]), _plot_edges(train_times, TRAIN_WINDOW[1])
    segments = []
    for row, column in np.argwhere(mask):
        x0, x1 = x_edges[column:column + 2]
        y0, y1 = y_edges[row:row + 2]
        if row == 0 or not mask[row - 1, column]:
            segments.append([(x0, y0), (x1, y0)])
        if row == mask.shape[0] - 1 or not mask[row + 1, column]:
            segments.append([(x0, y1), (x1, y1)])
        if column == 0 or not mask[row, column - 1]:
            segments.append([(x0, y0), (x0, y1)])
        if column == mask.shape[1] - 1 or not mask[row, column + 1]:
            segments.append([(x1, y0), (x1, y1)])
    return segments


def plot_group(group, significant_masks):
    """Each panel averages subjects within one direction, never directions."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import TwoSlopeNorm

    train_times = np.asarray(group['train_times'], float)
    test_times = np.asarray(group['test_times'], float)
    direction_means = np.asarray(group['direction_matrices'], float).mean(axis=0)
    masks = np.asarray(significant_masks, bool)
    shape = (len(train_times), len(test_times))
    if (direction_means.shape != (2,) + shape or masks.shape != (2,) + shape or min(shape) < 2):
        raise ValueError('Plot requires two rectangular direction matrices and matching axes/mask')
    figure, axes = plt.subplots(1, 2, figsize=(10., 4.8), sharex=True, sharey=True)
    titles = ('Dot R1 → line S2', 'Line R1 → dot S2')
    norm = TwoSlopeNorm(vmin=.45, vcenter=.5, vmax=.55)
    for axis, matrix, title, mask in zip(axes, direction_means, titles, masks):
        image = axis.pcolormesh(_plot_edges(test_times, TEST_WINDOW[1]),
                               _plot_edges(train_times, TRAIN_WINDOW[1]),
                               matrix, shading='flat',
                               cmap='RdBu_r', norm=norm, rasterized=True)
        axis.set(xlabel='Time to stimulus (s)', ylabel='Time to response (s)',
                 title=title, xlim=TEST_WINDOW, ylim=TRAIN_WINDOW)
        axis.axvline(0., color='gray', linestyle='--', linewidth=.7)
        axis.axhline(0., color='gray', linestyle='--', linewidth=.7)
        axis.grid(False)
        axis.spines['top'].set_visible(False)
        axis.spines['right'].set_visible(False)
        axis.tick_params(direction='out')
        if mask.any():
            axis.add_collection(LineCollection(_outline_segments(mask, train_times, test_times),
                                colors='black', linewidths=1.2, clip_on=False))
    figure.subplots_adjust(left=.065, right=.9, bottom=.23, top=.87, wspace=.25)
    color_axis = figure.add_axes([.925, .25, .014, .58])
    figure.colorbar(image, cax=color_axis, label='ROC AUC')
    figure.text(.5, .07,
                'Black outlines: subject-level cluster tests within each direction; '
                'p corrected across both directions.',
                ha='center', va='center', fontsize=8)
    return figure


def analyze_group(input_root, output_root, figure_root, subjects=None, cohort=None,
                  min_subjects=MIN_SUBJECTS, n_permutations=N_PERMUTATIONS,
                  alpha=ALPHA, cluster_forming_p=CLUSTER_FORMING_P,
                  random_state=RANDOM_STATE, n_jobs=N_JOBS):
    if isinstance(min_subjects, bool) or not isinstance(min_subjects, int) or min_subjects < 3:
        raise ValueError('min_subjects must be an integer >=3')
    for name, value, minimum in (('n_permutations', n_permutations, 2),
                                 ('random_state', random_state, 0), ('n_jobs', n_jobs, 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(name + ' must be an integer >= ' + str(minimum))
    if (random_state >= 2**32 or not np.isfinite(alpha) or not 0 < alpha < 1
            or not np.isfinite(cluster_forming_p) or not 0 < cluster_forming_p < 1):
        raise ValueError('Invalid seed, alpha or cluster-forming p')
    group = collect_subjects(input_root, subjects, cohort)
    output_root, figure_root = Path(output_root), Path(figure_root)
    output_root.mkdir(parents=True, exist_ok=True)
    # Invalidate only this analysis's known outputs before every fresh run.
    # A changed/insufficient cohort must not inherit a previous successful plot.
    for path in [output_root / (OUTPUT_STEM + '.npz'), output_root / 'clusters.csv',
                 figure_root / (OUTPUT_STEM + '.png'), figure_root / (OUTPUT_STEM + '.pdf')]:
        if path.exists():
            path.unlink()
    columns = ('subject', 'file', 'status', 'reason')
    _write_csv(output_root / 'included_subjects.csv', group['included'],
               columns + ('archive_sha256', 'data_fingerprint'))
    _write_csv(output_root / 'skipped_subjects.csv', group['skipped'], columns)
    _write_csv(output_root / 'rejected_subjects.csv', group['rejected'], columns)
    n_subjects = len(group['subjects'])
    summary = dict(schema=GROUP_SCHEMA, input_schema=SCHEMA, category=CATEGORY,
                   condition=CONDITION, status=('running' if n_subjects >= min_subjects
                                                else 'insufficient_subjects'),
                   n_subjects=n_subjects, min_subjects=min_subjects,
                   n_requested=len(group['requested']), n_skipped=len(group['skipped']),
                   n_rejected=len(group['rejected']), subjects=group['subjects'],
                   requested_subjects=group['requested'],
                   input_root=str(Path(input_root).resolve()),
                   statistical_unit='subject',
                   aggregation='CV mean within each direction, then equal-weight subjects within each direction',
                   primary_test='each direction against ROC AUC 0.5 across subjects, upper tail',
                   correction_family='2D cluster within each direction; Bonferroni across both directions',
                   directional_inference=True, bidirectional_average=False,
                   n_permutations=n_permutations,
                   n_primary_tests=0, cohort_complete=not group['rejected'],
                   reference_subject=(group['subjects'][0] if group['subjects'] else None),
                   alpha=alpha, cluster_forming_p=cluster_forming_p,
                   random_state=random_state, n_jobs=n_jobs,
                   model_preprocessing_config=group['config'])
    (output_root / 'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    if n_subjects < min_subjects:
        return summary
    try:
        # Subjects are the observations in EACH direction. Neither the two
        # directions nor CV repeats are pooled into additional observations.
        statistics = [load_temporal().run_cluster_test(
            group['direction_matrices'][:, index], .5, tail=1,
            n_permutations=n_permutations, alpha=alpha / len(DIRECTIONS),
            cluster_forming_p=cluster_forming_p, random_state=random_state, n_jobs=n_jobs)
            for index in range(len(DIRECTIONS))]
        summary['n_primary_tests'] = len(DIRECTIONS)
        shape = group['direction_matrices'].shape[2:]
        significant_masks = np.stack([result['significant_mask'] for result in statistics])
        directional_payload, clusters = {}, []
        direction_reports = {}
        for direction, result in zip(DIRECTIONS, statistics):
            masks = (np.stack(result['clusters']) if result['clusters']
                     else np.zeros((0,) + shape, dtype=bool))
            probabilities = np.minimum(1., len(DIRECTIONS) * result['cluster_p_values'])
            directional_payload.update({
                direction + '_cluster_masks': masks,
                direction + '_cluster_p_values_within_direction': result['cluster_p_values'],
                direction + '_cluster_p_values': probabilities,
                direction + '_h0': result['h0'],
                direction + '_threshold': result['threshold'],
            })
            direction_reports[direction] = dict(n_subjects=n_subjects,
                n_clusters=len(masks), n_significant_clusters=int((probabilities < alpha).sum()))
            for index, (mask, probability, unadjusted) in enumerate(zip(
                    masks, probabilities, result['cluster_p_values'])):
                rows, columns = np.nonzero(mask)
                clusters.append(dict(direction=direction, cluster=index + 1,
                    p_value=float(probability), p_within_direction=float(unadjusted),
                    significant=bool(probability < alpha), n_cells=int(mask.sum()),
                    t_mass=float(result['t_obs'][mask].sum()),
                    train_start_s=float(group['train_times'][rows.min()]),
                    train_last_sample_s=float(group['train_times'][rows.max()]),
                    test_start_s=float(group['test_times'][columns.min()]),
                    test_last_sample_s=float(group['test_times'][columns.max()])))
        archive_path = output_root / (OUTPUT_STEM + '.npz')
        np.savez_compressed(
            archive_path, schema=GROUP_SCHEMA, input_schema=SCHEMA, category=CATEGORY,
            condition=CONDITION, subjects=np.asarray(group['subjects'], dtype=str),
            direction_order=np.asarray(DIRECTIONS),
            statistical_unit='subject', aggregation=summary['aggregation'],
            metadata_json=_canonical_json(group['config']),
            train_times=group['train_times'], test_times=group['test_times'],
            ch_names=group['ch_names'], ch_types=group['ch_types'],
            direction_subject_matrices=group['direction_matrices'],
            direction_group_means=group['direction_matrices'].mean(axis=0),
            direction_group_sd=group['direction_matrices'].std(axis=0, ddof=1),
            direction_t_obs=np.stack([result['t_obs'] for result in statistics]),
            direction_significant_masks=significant_masks,
            directional_inference=True, bidirectional_average=False,
            correction=summary['correction_family'],
            chance_level=.5, tail=1, n_subjects=n_subjects, n_permutations=n_permutations,
            alpha=alpha, cluster_forming_p=cluster_forming_p,
            random_state=random_state, n_jobs=n_jobs,
            source_archive_sha256=np.asarray([row['archive_sha256'] for row in group['included']]),
            source_data_fingerprints=np.asarray([row['data_fingerprint'] for row in group['included']]),
            **directional_payload)
        _write_csv(output_root / 'clusters.csv', clusters,
                   ('direction', 'cluster', 'p_value', 'p_within_direction', 'significant', 'n_cells', 't_mass',
                    'train_start_s', 'train_last_sample_s', 'test_start_s', 'test_last_sample_s'))
        figure_root.mkdir(parents=True, exist_ok=True)
        figure = plot_group(group, significant_masks)
        import matplotlib.pyplot as plt
        try:
            for extension in ('png', 'pdf'):
                figure.savefig(figure_root / (OUTPUT_STEM + '.' + extension),
                               dpi=300, bbox_inches='tight')
        finally:
            plt.close(figure)
        summary.update(status=('complete' if not group['rejected'] else 'complete_with_rejections'),
                       n_clusters=len(clusters),
                       n_significant_clusters=sum(row['significant'] for row in clusters),
                       n_significant_cells=int(significant_masks.sum()), directions=direction_reports,
                       cluster_thresholds=[float(result['threshold']) for result in statistics],
                       archive=str(archive_path.resolve()),
                       figures=[str((figure_root / (OUTPUT_STEM + '.' + ext)).resolve())
                                for ext in ('png', 'pdf')])
    except Exception as exc:
        summary.update(status='failed', reason=type(exc).__name__ + ': ' + str(exc))
        (output_root / 'summary.json').write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        # Do not retain partial exports after a failed inference/render.
        for path in [output_root / (OUTPUT_STEM + '.npz'), output_root / 'clusters.csv',
                     figure_root / (OUTPUT_STEM + '.png'), figure_root / (OUTPUT_STEM + '.pdf')]:
            if path.exists():
                path.unlink()
        raise
    (output_root / 'summary.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--input-root', type=Path)
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--figure-root', type=Path)
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument('--subjects', nargs='+')
    selector.add_argument('--cohort', type=Path)
    parser.add_argument('--min-subjects', type=int, default=MIN_SUBJECTS)
    parser.add_argument('--n-permutations', type=int, default=N_PERMUTATIONS)
    parser.add_argument('--alpha', type=float, default=ALPHA)
    parser.add_argument('--cluster-forming-p', type=float, default=CLUSTER_FORMING_P)
    parser.add_argument('--random-state', type=int, default=RANDOM_STATE)
    parser.add_argument('--n-jobs', type=int, default=N_JOBS)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        summary = analyze_group(
            args.input_root or args.project_root / 'results' / 'decoding_r1_s2_dot_line_discrete',
            args.output_root or args.project_root / 'results' / 'group_r1_s2_dot_line_discrete',
            args.figure_root or args.project_root / 'figures' / 'group_r1_s2_dot_line_discrete',
            subjects=args.subjects, cohort=args.cohort, min_subjects=args.min_subjects,
            n_permutations=args.n_permutations, alpha=args.alpha,
            cluster_forming_p=args.cluster_forming_p,
            random_state=args.random_state, n_jobs=args.n_jobs)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print('Group analysis failed: ' + str(exc), file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary['status'] == 'complete' and not summary['n_rejected'] else 1


if __name__ == '__main__':
    sys.exit(main())
