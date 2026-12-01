"""Discrete-only group tests of three full w1 cross-lock AUC matrices."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import time
from importlib.metadata import version, PackageNotFoundError

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
CATEGORY = 'discrete'
DIRECTIONS = ('s1_to_r1', 's1_to_s2', 'r1_to_s2')
SCHEMA = 'w1-full-matrix-discrete-cluster-v1'
MANIFEST_SCHEMA = 'w1-full-matrix-discrete-manifest-v1'
GROUP_SCHEMA = 'functional-cross-lock-group-v1'
DISCRETE_ROOT = PROJECT_ROOT / 'results' / 'group_cross_task_generalization_discrete'
RESULT_DIR = PROJECT_ROOT / 'results' / 'group_w1_generalization_discrete'
FIGURE_DIR = PROJECT_ROOT / 'figures' / 'group_w1_generalization_discrete'
CODE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
CORRECTION_SCOPE = 'Cluster correction within each full train-time by test-time matrix'
INFERENCE_NOTE = 'Subject-level sign-flip clusters test ROC AUC > 0.5; cluster membership is not a cellwise test.'


def _expected(direction):
    if direction not in DIRECTIONS:
        raise ValueError('Unsupported w1 cross-lock direction: ' + str(direction))
    train_lock, test_lock = direction.split('_to_')
    expected = dict(condition=direction + '_w1_all_all', family='standard',
        train_lock=train_lock, test_lock=test_lock, target='w1', scoring='roc_auc', chance_level=.5)
    return expected, dict(expected, lock=train_lock, subset='all', session_set='all', model_kind='fixed_logreg')


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _scalar(archive, name):
    if name not in archive:
        raise ValueError('Missing group field: ' + name)
    value = np.asarray(archive[name])
    if value.shape != ():
        raise ValueError('Expected scalar field: ' + name)
    return value.item()


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError('%s must be an integer >= %d' % (name, minimum))
    return int(value)


def _object(text, name):
    try:
        value = json.loads(str(text))
        _json(value)  # Reject JSON NaN/Infinity, including in nested metadata.
    except (TypeError, ValueError) as error:
        raise ValueError('Invalid JSON in ' + name) from error
    if not isinstance(value, dict):
        raise ValueError(name + ' must contain an object')
    return value


def _identity(value, expected, name):
    for key, wanted in expected.items():
        if key not in value or value[key] != wanted:
            raise ValueError('%s has incompatible %s (expected %r)' % (name, key, wanted))


def _axis(values, name):
    axis = np.asarray(values, dtype=float)
    if axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all():
        raise ValueError(name + ' must be a finite one-dimensional time axis')
    ticks = np.rint(axis * 100.).astype(np.int64)
    if (not np.allclose(axis, ticks / 100., atol=1e-8, rtol=0.)
            or not np.all(np.diff(ticks) == 1)):
        raise ValueError(name + ' must be a complete, increasing regular 100 Hz grid')
    return axis, ticks


def _selection(ticks, expected, name):
    indices = np.flatnonzero(np.isin(ticks, expected))
    if not np.array_equal(ticks[indices], expected):
        raise ValueError('Missing or duplicated time samples for ' + name)
    return indices


def _pair(values, name):
    result = np.asarray(values, dtype=float)
    if result.shape != (2,) or not np.isfinite(result).all() or result[0] >= result[1]:
        raise ValueError('Invalid baseline/crop bounds: ' + name)
    return result


def _validate_metadata(metadata, spec, category, axes, direction):
    expected, nested = _expected(direction)
    _identity(spec, nested, 'spec_json')
    _identity(metadata, dict(nested, category=category), 'metadata_json')
    for key, value in spec.items():
        if key in metadata and metadata[key] != value:
            raise ValueError('Specification/metadata mismatch: ' + key)
    for key in ('label_definition', 'source'):
        if not isinstance(spec.get(key), str) or not spec[key].strip() or metadata.get(key) != spec[key]:
            raise ValueError('Missing or inconsistent ' + key)
    _integer(metadata.get('n_splits'), 'n_splits', 1)
    _integer(metadata.get('random_state'), 'random_state')
    if metadata.get('cv_kind') != 'StratifiedShuffleSplit':
        raise ValueError('Expected StratifiedShuffleSplit AUC provenance')
    test_size = metadata.get('test_size')
    if isinstance(test_size, bool) or not isinstance(test_size, (int, float)) or not 0 < test_size < 1:
        raise ValueError('Invalid original test_size')
    channels = metadata.get('ch_names')
    if (not isinstance(channels, list) or not channels or len(set(channels)) != len(channels)
            or any(not isinstance(c, str) or not c.strip() for c in channels)):
        raise ValueError('Invalid or duplicated channel identities')
    _object(metadata.get('model_json'), 'model_json')
    for side, axis in axes.items():
        _pair(metadata.get(side + '_baseline'), side + '_baseline')
        crop = _pair(metadata.get(side + '_crop'), side + '_crop')
        if metadata.get(side + '_baseline_applied') is not True:
            raise ValueError('Unapplied baseline in ' + side + ' metadata')
        if metadata.get(side + '_resample_hz') != 100.:
            raise ValueError('Expected 100 Hz in ' + side + ' metadata')
        if not isinstance(metadata.get(side + '_preprocessing_schema'), str) or not metadata[side + '_preprocessing_schema'].strip():
            raise ValueError('Missing preprocessing schema for ' + side)
        if axis[0] < crop[0] - .0051 or axis[-1] > crop[1] + .0051:
            raise ValueError('Time axis lies outside recorded ' + side + ' crop')


def _validate_provenance(provenance, subjects, metadata):
    if len(provenance) != len(subjects):
        raise ValueError('Subject provenance count disagrees with the cohort')
    n_splits = metadata['n_splits']
    for subject, record in zip(subjects, provenance):
        if record.get('subject') != subject or record.get('metadata') != metadata:
            raise ValueError('Subject identity/metadata mismatch in provenance: ' + subject)
        if (not isinstance(record.get('file'), str) or not record['file'].strip()
                or re.fullmatch(r'[0-9a-fA-F]{64}', str(record.get('sha256', ''))) is None):
            raise ValueError('Missing source file identity/hash for ' + subject)
        for key in ('input_fingerprint', 'train_input_fingerprint', 'test_input_fingerprint'):
            if not isinstance(record.get(key), str) or not record[key].strip():
                raise ValueError('Missing ' + key + ' for ' + subject)
        n_trials = _integer(record.get('n_trials'), 'n_trials', 2)
        keys = record.get('trial_keys')
        if (not isinstance(keys, list) or len(keys) != n_trials or len(set(keys)) != n_trials
                or any(not isinstance(key, str) or not key.strip() for key in keys)):
            raise ValueError('Invalid unique trial keys for ' + subject)
        original = np.asarray(record.get('trial_indices'))
        if (original.shape != (n_trials,) or original.dtype.kind not in 'iu'
                or np.any(original < 0) or len(np.unique(original)) != n_trials):
            raise ValueError('Invalid original trial indices for ' + subject)
        labels = np.asarray(record.get('labels'))
        if labels.shape != (n_trials,) or not np.array_equal(np.unique(labels), [0, 1]):
            raise ValueError('Invalid binary labels for ' + subject)
        split_arrays = {}
        for side in ('train', 'test'):
            indices = np.asarray(record.get(side + '_indices'))
            if (indices.ndim != 2 or indices.shape[0] != n_splits or indices.shape[1] < 2
                    or indices.dtype.kind not in 'iu' or np.any(indices < 0) or np.any(indices >= n_trials)
                    or np.any(np.diff(np.sort(indices, axis=1), axis=1) == 0)):
                raise ValueError('Invalid ' + side + ' split indices for ' + subject)
            classes = labels[indices]
            if np.any(np.all(classes == 0, axis=1) | np.all(classes == 1, axis=1)):
                raise ValueError('Single-class split in ' + subject)
            split_arrays[side] = indices
            supplied = record.get(side + '_input_metadata')
            if not isinstance(supplied, dict):
                raise ValueError('Missing ' + side + ' input provenance for ' + subject)
            for key in ('baseline', 'baseline_applied', 'crop', 'resample_hz', 'preprocessing_schema'):
                if supplied.get(key) != metadata[side + '_' + key]:
                    raise ValueError('Input preprocessing provenance mismatch: ' + side + '_' + key)
        train, test = split_arrays['train'], split_arrays['test']
        if (train.shape[1] + test.shape[1] != n_trials
                or test.shape[1] != int(np.ceil(metadata['test_size'] * n_trials))
                or any(np.intersect1d(left, right).size for left, right in zip(train, test))):
            raise ValueError('Overlapping or incomplete held-out trial partition for ' + subject)
        # Original absolute paths can belong to another operating system/server.
        # Their presence and saved hashes are audited; no local accessibility is required.


def load_group_result(path, category, direction, min_subjects=3):
    """Read the formal successful group cohort without further subject exclusions."""
    _integer(min_subjects, 'min_subjects', 3)
    expected, nested = _expected(direction)
    if category != CATEGORY:
        raise ValueError('This analysis requires discrete group data')
    path = Path(path).resolve()
    content = path.read_bytes()
    checksum = hashlib.sha256(content).hexdigest()
    with np.load(io.BytesIO(content), allow_pickle=False) as saved:
        top = {key: _scalar(saved, key) for key in expected}
        _identity(top, expected, 'group archive')
        if (_scalar(saved, 'schema') != GROUP_SCHEMA or _scalar(saved, 'category') != category
                or _scalar(saved, 'status') != 'done'):
            raise ValueError('A successful matching functional cross-lock group archive is required')
        if any(str(_scalar(saved, key)).strip() for key in ('error', 'reason')):
            raise ValueError('Successful group archive contains an error/reason')
        subjects = np.asarray(saved['subjects'])
        if (subjects.ndim != 1 or subjects.dtype.kind not in 'US' or len(subjects) < min_subjects
                or len(np.unique(subjects)) != len(subjects)
                or any(re.fullmatch(r'sub\d+', str(subject)) is None for subject in subjects)):
            raise ValueError('Insufficient or invalid/duplicated subject identities')
        subjects = subjects.astype(str)
        train, train_ticks = _axis(saved['train_times'], 'train_times')
        test, test_ticks = _axis(saved['test_times'], 'test_times')
        matrices = np.asarray(saved['subject_means'], dtype=float)
        if (matrices.shape != (len(subjects), len(train), len(test)) or not np.isfinite(matrices).all()
                or np.any(matrices < 0.) or np.any(matrices > 1.)):
            raise ValueError('Invalid subject AUC matrices, including outside the selected window')
        for key, expected in (('scores_mean', matrices.mean(axis=0)),
                              ('scores_sem', matrices.std(axis=0, ddof=1) / np.sqrt(len(subjects)))):
            observed = np.asarray(saved[key], dtype=float)
            if observed.shape != expected.shape or not np.allclose(observed, expected, rtol=1e-10, atol=1e-12):
                raise ValueError('Group ' + key + ' disagrees with the subject matrices')
        metadata_text, spec_text = str(_scalar(saved, 'metadata_json')), str(_scalar(saved, 'spec_json'))
        metadata, spec = _object(metadata_text, 'metadata_json'), _object(spec_text, 'spec_json')
        _validate_metadata(metadata, spec, category, dict(train=train, test=test), direction)
        provenance_text = np.asarray(saved['subject_provenance_json'])
        if provenance_text.shape != subjects.shape or provenance_text.dtype.kind not in 'US':
            raise ValueError('Invalid subject provenance array')
        provenance = [_object(item, 'subject_provenance_json') for item in provenance_text]
        _validate_provenance(provenance, subjects.tolist(), metadata)
        excluded_text = str(_scalar(saved, 'excluded_json'))
        try:
            excluded = json.loads(excluded_text)
            _json(excluded)
        except (TypeError, ValueError) as error:
            raise ValueError('Invalid original exclusions') from error
        if not isinstance(excluded, list) or any(not isinstance(item, dict) for item in excluded):
            raise ValueError('Original exclusions must be a list of records')
    return dict(subjects=subjects, subject_means=matrices, train_times=train, test_times=test,
                metadata=metadata, spec=spec, provenance=provenance, excluded=excluded,
                metadata_json=metadata_text, spec_json=spec_text,
                subject_provenance_json=provenance_text.copy(), excluded_json=excluded_text,
                source_file=str(path), source_sha256=checksum, category=category, direction=direction)


def _replace(source, target):
    for attempt in range(8):
        try:
            os.replace(str(source), str(target))
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.025 * (attempt + 1))


def _atomic_npz(path, values):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=str(path.parent), suffix='.npz', delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **values)
            handle.flush()
            os.fsync(handle.fileno())
        _replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _csv(path, rows, columns):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8-sig', newline='',
                                         dir=str(path.parent), suffix='.csv', delete=False) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        _replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _software():
    versions = {}
    for package in ('numpy', 'scipy', 'mne', 'matplotlib'):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = 'not installed'
    return _json(versions)


def _input_path(root, category, direction):
    condition = direction + '_w1_all_all'
    return (Path(root) / 'standard' / 'cross_lock' / condition
            / (condition + '_group_cross_generalization_' + category + '.npz')).resolve()


def _same_file(left, right):
    if Path(left).resolve() == Path(right).resolve():
        return True
    try:
        return os.path.samefile(str(left), str(right))
    except (FileNotFoundError, OSError):
        return False


def _output_guard(inputs, outputs, overwrite):
    for output in outputs:
        if any(_same_file(output, source) for source in inputs):
            raise ValueError('An output aliases an original group input: ' + str(output))
    for index, output in enumerate(outputs):
        if any(_same_file(output, other) for other in outputs[index + 1:]):
            raise ValueError('Output files alias one another: ' + str(output))
    if not overwrite and any(path.exists() or path.is_symlink() for path in outputs):
        raise FileExistsError('Analysis output exists; pass --overwrite to replace these results')


def _group_payload(group):
    return dict(subjects=group['subjects'], subject_means=group['subject_means'],
        scores_mean=group['subject_means'].mean(axis=0),
        scores_sem=group['subject_means'].std(axis=0, ddof=1) / np.sqrt(len(group['subjects'])),
        metadata_json=group['metadata_json'], spec_json=group['spec_json'],
        subject_provenance_json=group['subject_provenance_json'], excluded_json=group['excluded_json'],
        source_file=group['source_file'], source_sha256=group['source_sha256'],
        source_excluded_count=len(group['excluded']), n_subjects=len(group['subjects']))


def run_matrix_test(subject_auc, *, n_permutations=10000, random_state=12345,
                    n_jobs=1, alpha=.05, cluster_forming_p=.05):
    """Test one CV-averaged AUC matrix per discrete subject against chance."""
    from temporal_group import run_cluster_test
    auc = np.asarray(subject_auc, dtype=float)
    if (auc.ndim != 3 or len(auc) < 3 or not np.isfinite(auc).all()
            or np.any((auc < 0) | (auc > 1))):
        raise ValueError('Need >=3 discrete subjects with finite ROC AUC matrices')
    statistics = run_cluster_test(auc, .5, tail=1, n_permutations=n_permutations,
        random_state=random_state, n_jobs=n_jobs, alpha=alpha,
        cluster_forming_p=cluster_forming_p)
    shape = auc.shape[1:]
    return dict(t_obs=statistics['t_obs'],
        cluster_masks=np.stack(statistics['clusters']) if statistics['clusters'] else np.empty((0,) + shape, bool),
        cluster_p_values=statistics['cluster_p_values'], significant_mask=statistics['significant_mask'],
        h0=statistics['h0'], threshold=statistics['threshold'], tail=1, chance_level=.5,
        correction_scope=CORRECTION_SCOPE, permutation_method='subject-level random sign flips')


def _paths(result_dir, figure_dir):
    outputs = {}
    for direction in DIRECTIONS:
        prefix = direction + '_w1_discrete_cluster'
        outputs[direction] = dict(result_file=result_dir / (prefix + '.npz'),
            figure_file=figure_dir / (prefix + '.png'),
            clusters_file=result_dir / (prefix + '_clusters.csv'),
            cells_file=result_dir / (prefix + '_cells.csv'))
    return result_dir / 'w1_generalization_discrete.npz', outputs


def _tables(paths, payload):
    rows = []
    cell_probabilities = np.ones(payload['scores_mean'].shape)
    for index, (mask, probability) in enumerate(zip(payload['cluster_masks'], payload['cluster_p_values'])):
        cell_probabilities[mask] = np.minimum(cell_probabilities[mask], probability)
        rows.append(dict(cluster=index, cluster_p=float(probability), n_cells=int(mask.sum()),
                         significant=bool(probability < payload['alpha'])))
    _csv(paths['clusters_file'], rows, ('cluster', 'cluster_p', 'n_cells', 'significant'))
    rows = [dict(train_time=float(payload['train_times'][a]), test_time=float(payload['test_times'][b]),
                 mean_auc=float(payload['scores_mean'][a, b]), sem_auc=float(payload['scores_sem'][a, b]),
                 t_obs=float(payload['t_obs'][a, b]), cluster_p=float(cell_probabilities[a, b]),
                 significant_cluster_member=bool(payload['significant_mask'][a, b]))
            for a, b in np.ndindex(payload['scores_mean'].shape)]
    _csv(paths['cells_file'], rows,
         ('train_time', 'test_time', 'mean_auc', 'sem_auc', 't_obs', 'cluster_p', 'significant_cluster_member'))


def _plot(path, payload):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from cross_generalization_group import plot_matrix
    source, target = payload['direction'].split('_to_')
    figure = plot_matrix(payload['scores_mean'], payload['train_times'], payload['test_times'],
        payload['significant_mask'], 'discrete | %s → %s | w1' % (source.upper(), target.upper()),
        scoring='roc_auc', chance_level=.5, train_lock=source, test_lock=target)
    try:
        figure.savefig(path, dpi=200)
    finally:
        plt.close(figure)


def run_analysis(discrete_root=DISCRETE_ROOT, result_dir=RESULT_DIR, figure_dir=FIGURE_DIR,
                 *, n_permutations=10000, random_state=12345, n_jobs=1, alpha=.05,
                 cluster_forming_p=.05, min_subjects=3, overwrite=False):
    """Recompute discrete-only inference from successful formal group archives."""
    from temporal_group import _validate_stat_options
    _validate_stat_options(n_permutations, n_jobs, random_state, min_subjects)
    if not 0 < alpha < 1 or not 0 < cluster_forming_p < 1:
        raise ValueError('Invalid alpha or cluster-forming probability')
    root, out, figures = map(lambda value: Path(value).resolve(), (discrete_root, result_dir, figure_dir))
    manifest_file, paths = _paths(out, figures)
    sources = {direction: _input_path(root, CATEGORY, direction) for direction in DIRECTIONS}
    owned = [manifest_file] + [path for group in paths.values() for path in group.values()]
    _output_guard(list(sources.values()), owned, overwrite)
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    state = dict(schema=MANIFEST_SCHEMA, category=CATEGORY, status='pending', error='',
                 directions=np.asarray(DIRECTIONS), correction_scope=CORRECTION_SCOPE,
                 n_permutations=n_permutations, random_state=random_state)
    _atomic_npz(manifest_file, state)
    payloads = {}
    try:
        groups = {direction: load_group_result(path, CATEGORY, direction, min_subjects)
                  for direction, path in sources.items()}
        for direction, group in groups.items():
            print('[TEST] discrete %s | n=%d' % (direction, len(group['subjects'])), flush=True)
            payload = dict(schema=SCHEMA, category=CATEGORY, direction=direction, status='pending',
                error='', train_times=group['train_times'], test_times=group['test_times'],
                alpha=alpha, cluster_forming_p=cluster_forming_p, n_permutations=n_permutations,
                random_state=random_state, n_jobs=n_jobs, analysis_code_sha256=CODE_SHA256,
                software_versions_json=_software(), inference_note=INFERENCE_NOTE,
                **_group_payload(group))
            payload.update(run_matrix_test(group['subject_means'], n_permutations=n_permutations,
                random_state=random_state, n_jobs=n_jobs, alpha=alpha,
                cluster_forming_p=cluster_forming_p))
            _tables(paths[direction], payload)
            _plot(paths[direction]['figure_file'], payload)
            payloads[direction] = payload
        for direction, group in groups.items():
            if hashlib.sha256(Path(group['source_file']).read_bytes()).hexdigest() != group['source_sha256']:
                raise ValueError('Source group archive changed during analysis')
        for direction, payload in payloads.items():
            payload['status'] = 'done'
            _atomic_npz(paths[direction]['result_file'], payload)
        state.update(status='done', n_subjects=np.asarray([len(groups[d]['subjects']) for d in DIRECTIONS]),
                     source_files=np.asarray([groups[d]['source_file'] for d in DIRECTIONS]),
                     source_sha256=np.asarray([groups[d]['source_sha256'] for d in DIRECTIONS]))
        _atomic_npz(manifest_file, state)
        print('[DONE] discrete w1 generalization: ' + str(manifest_file), flush=True)
        return dict(status='done', manifest_file=str(manifest_file),
                    directions={d: {key: str(path) for key, path in group.items()} for d, group in paths.items()})
    except BaseException as error:
        detail = '%s: %s' % (type(error).__name__, error)
        for direction, group_paths in paths.items():
            for key in ('figure_file', 'clusters_file', 'cells_file'):
                group_paths[key].unlink(missing_ok=True)
            _atomic_npz(group_paths['result_file'], dict(schema=SCHEMA, category=CATEGORY,
                        direction=direction, status='error', error=detail))
        state.update(status='error', error=detail)
        _atomic_npz(manifest_file, state)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--discrete-root', '--input-root', dest='discrete_root', type=Path, default=DISCRETE_ROOT)
    parser.add_argument('--result-dir', type=Path, default=RESULT_DIR)
    parser.add_argument('--figure-dir', type=Path, default=FIGURE_DIR)
    parser.add_argument('--n-permutations', type=int, default=10000)
    parser.add_argument('--random-state', type=int, default=12345)
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--alpha', type=float, default=.05)
    parser.add_argument('--cluster-forming-p', type=float, default=.05)
    parser.add_argument('--min-subjects', type=int, default=3)
    parser.add_argument('--overwrite', action='store_true')
    return run_analysis(**vars(parser.parse_args(argv)))


if __name__ == '__main__':
    main()


