"""Read-only LOSO recovery validation using only the standard library and NumPy.

The original generated jobs are authoritative. This module never imports their
models, writes an archive, fits an estimator, or uses job completion markers.
"""
import ast
import hashlib
import json
from pathlib import Path
import re

import numpy as np


CATEGORIES = ('discrete', 'nondiscrete')
LOCKS = ('s1', 's2')
DIRECTIONS = ('dot_to_line', 'line_to_dot')
FOLD_SCHEMA = 'dot-line-loso-fold-v1'
INPUT_SCHEMA = 'dot-line-loso-input-v1'
COHORT_SCHEMA = 'dot-line-loso-cohort-v1'


class ResumeConflict(ValueError):
    """Recovery cannot safely overwrite or reinterpret the existing artifacts."""


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key: ' + key)
        result[key] = value
    return result


def read_json(path):
    try:
        with Path(path).open('r', encoding='utf-8-sig') as stream:
            value = json.load(stream, object_pairs_hook=_unique_pairs,
                              parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON: ' + value)))
        if not isinstance(value, dict):
            raise ValueError('Expected a JSON object')
        return value
    except (OSError, ValueError, TypeError) as error:
        raise ResumeConflict('Cannot read JSON {}: {}'.format(path, error)) from error


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _require(ok, message):
    if not ok:
        raise ResumeConflict(message)


def _positive_integer(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _subjects(values):
    _require(isinstance(values, list) and len(values) >= 2
             and all(isinstance(value, str) and re.fullmatch(r'sub\d+', value) for value in values)
             and len(set(values)) == len(values), 'Invalid frozen subject list')
    return values


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _lines(path):
    try:
        values = Path(path).read_text(encoding='utf-8-sig').splitlines()
    except OSError as error:
        raise ResumeConflict('Missing original task/resource list: ' + str(path)) from error
    _require(values and all(value and value == value.strip() for value in values),
             'Empty or malformed task/resource list: ' + str(path))
    return values


def _literal(node, values):
    """Resolve frozen configuration literals without executing any Python."""
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        result = [_literal(value, values) for value in node.elts]
        return tuple(result) if isinstance(node, ast.Tuple) else result
    if isinstance(node, ast.Dict):
        return {_literal(key, values): _literal(value, values) for key, value in zip(node.keys, node.values)}
    return ast.literal_eval(node)


def _assignments(path):
    try:
        tree = ast.parse(Path(path).read_text(encoding='utf-8-sig'), str(path))
        values, nodes = {}, {}
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    nodes[target.id] = node.value
                    try:
                        values[target.id] = _literal(node.value, values)
                    except (ValueError, TypeError, KeyError):
                        pass
        return values, nodes
    except (OSError, ValueError, SyntaxError) as error:
        raise ResumeConflict('Invalid frozen Python file: ' + str(path)) from error


def _preprocessing(folder, lock):
    values, _ = _assignments(folder / 'common_settings.py')
    try:
        config = values['LOCK_CONFIGS'][lock]
        result = dict(preprocessing_schema=values['PREPROCESSING_SCHEMA'], baseline=list(config['baseline']),
                      crop=list(config['crop']), resample_hz=config['resample_hz'],
                      label_rule='abs1 >= subject_w1', label_schema=values['CONFIDENCE_LABEL_SCHEMA'])
        _require(len(result['baseline']) == 2 and len(result['crop']) == 2
                 and np.isfinite(result['baseline'] + result['crop']).all()
                 and result['crop'][0] < result['crop'][1] and result['resample_hz'] > 0,
                 'Invalid frozen preprocessing configuration')
        return result
    except (KeyError, TypeError, ValueError) as error:
        raise ResumeConflict('Cannot establish frozen preprocessing: ' + str(folder)) from error


def _model(settings):
    return dict(penalty='l1', solver='liblinear', class_weight='balanced', scaler='StandardScaler',
                random_state=settings['random_state'], c_value=float(settings['c_value']),
                max_iter=settings['max_iter'], training='all_other_subject_source_trials', train_fraction=1.0)


def _validate_frozen_python(path, root, category, subjects, settings, lock, analysis, subject, direction):
    values, nodes = _assignments(path)
    expected = dict(CATEGORY=category, subjects=subjects, load_data=lock, decode_type='w1',
                    analysis=analysis, sub=subject, direction=direction,
                    n_jobs=1 if analysis == 'prepare' else settings['n_jobs'],
                    random_state=settings['random_state'], c_value=settings['c_value'], max_iter=settings['max_iter'])
    for key, value in expected.items():
        _require(values.get(key) == value, 'Frozen job configuration differs: {}: {}'.format(path, key))
    node = nodes.get('PROJECT_ROOT')
    _require(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'Path'
             and len(node.args) == 1 and not node.keywords, 'Missing frozen project root: ' + str(path))
    try:
        frozen_root = Path(ast.literal_eval(node.args[0])).resolve()
    except (ValueError, TypeError) as error:
        raise ResumeConflict('Invalid frozen project root: ' + str(path)) from error
    _require(frozen_root == root, 'Frozen job belongs to a different project: ' + str(path))


def load_bundles(root, source_run):
    """Check exact original queues, configuration, and every generated artifact."""
    root, source_run = Path(root).resolve(), Path(source_run).resolve()
    prepare = [Path(value).resolve() for value in _lines(source_run / 'prepare_tasks.txt')]
    fold = [Path(value).resolve() for value in _lines(source_run / 'fold_tasks.txt')]
    _require(len(prepare) in (2, 4) and len(set(prepare)) == len(prepare) and len(set(fold)) == len(fold),
             'Original prepare/fold task lists contain missing or duplicate jobs')
    folders = {}
    for path in prepare:
        match = re.fullmatch(r'proc_prepare_(s1|s2)_w1_(discrete|nondiscrete)\.sh', path.name)
        _require(match is not None and path.parent.parent == root / 'scripts/py',
                 'Original preparation path is outside its project bundle: ' + str(path))
        category = match.group(2)
        _require(category not in folders or folders[category] == path.parent,
                 'Multiple frozen bundles for category ' + category)
        folders[category] = path.parent
    _require('discrete' in folders and set(folders).issubset(CATEGORIES),
             'A frozen discrete bundle is required')
    result, expected_prepare, expected_fold, common_resources = {}, [], [], None
    for category in CATEGORIES:
        if category not in folders:
            continue
        folder = folders[category]
        manifest = read_json(folder / 'subjects.json')
        _require(manifest.get('schema') == 'dot-line-loso-jobs-v1' and manifest.get('category') == category,
                 'Frozen bundle schema/category mismatch: ' + str(folder))
        subjects = _subjects(manifest.get('subjects'))
        _require(manifest.get('locks') == list(LOCKS) and manifest.get('targets') == ['w1']
                 and manifest.get('directions') == list(DIRECTIONS), 'Frozen bundle condition set differs: ' + category)
        settings, resources = manifest.get('settings'), manifest.get('resources')
        _require(isinstance(settings, dict) and set(settings) == {'n_jobs', 'random_state', 'c_value', 'max_iter'},
                 'Missing frozen model settings: ' + category)
        _require(_positive_integer(settings['n_jobs']) and _positive_integer(settings['max_iter'])
                 and isinstance(settings['random_state'], int) and not isinstance(settings['random_state'], bool)
                 and 0 <= settings['random_state'] < 2**32
                 and isinstance(settings['c_value'], (int, float)) and not isinstance(settings['c_value'], bool)
                 and np.isfinite(settings['c_value']) and settings['c_value'] > 0, 'Invalid frozen model settings')
        _require(isinstance(resources, dict) and set(resources) == {'cpus', 'mem_gb', 'wall_time', 'account'}
                 and resources['cpus'] == settings['n_jobs'] and _positive_integer(resources['mem_gb'])
                 and isinstance(resources['wall_time'], str) and re.fullmatch(r'\d+:\d{2}:\d{2}', resources['wall_time'])
                 and resources['account'] == 'ChenQi_13', 'Invalid frozen job resources')
        _require(common_resources is None or common_resources == resources, 'Frozen category resources differ')
        common_resources = resources
        artifacts = {'common_settings.py', 'utils.py', 'eeg_baseline.py'}
        own_prepare, own_fold = [], []
        definitions = []
        for lock in LOCKS:
            stem = 'prepare_{}_w1_{}'.format(lock, category)
            own_prepare.append('proc_' + stem + '.sh')
            artifacts.update((own_prepare[-1], stem + '.py'))
            definitions.append((stem + '.py', lock, 'prepare', subjects[0], DIRECTIONS[0]))
            for subject in subjects:
                for direction in DIRECTIONS:
                    stem = '{}_{}_w1_{}_{}'.format(subject, lock, direction, category)
                    own_fold.append('proc_' + stem + '.sh')
                    artifacts.update((own_fold[-1], 'decode_' + stem + '.py'))
                    definitions.append(('decode_' + stem + '.py', lock, 'fold', subject, direction))
        _require(_lines(folder / 'prepare_jobs.txt') == own_prepare and _lines(folder / 'jobs.txt') == own_fold,
                 'Frozen internal job list differs from its subjects/conditions: ' + category)
        hashes = manifest.get('artifact_sha256')
        _require(isinstance(hashes, dict) and set(hashes) == artifacts, 'Incomplete frozen artifact hash list: ' + category)
        for name, digest in hashes.items():
            artifact = (folder / name).resolve()
            _require(artifact.parent == folder and _hash(digest), 'Invalid frozen artifact path/hash: ' + name)
            try:
                actual = sha256(artifact)
            except OSError as error:
                raise ResumeConflict('Missing frozen artifact: ' + str(artifact)) from error
            _require(actual == digest, 'Frozen artifact SHA256 changed: ' + str(artifact))
            if name.endswith('.sh'):
                _require(artifact.read_text(encoding='utf-8-sig').startswith('#!/bin/bash -l\n'),
                         'Frozen shell must use a login bash: ' + str(artifact))
        for name, lock, analysis, subject, direction in definitions:
            _validate_frozen_python(folder / name, root, category, subjects, settings, lock, analysis, subject, direction)
        expected_prepare.extend(folder / name for name in own_prepare)
        expected_fold.extend(folder / name for name in own_fold)
        result[category] = dict(folder=folder, manifest=manifest, subjects=subjects, settings=settings,
                                resources=resources, category=category, locks=list(LOCKS), directions=list(DIRECTIONS),
                                preprocessing={lock: _preprocessing(folder, lock) for lock in LOCKS})
    _require(prepare == expected_prepare and fold == expected_fold,
             'Original run task queues differ from exact frozen cohort order')
    resources = common_resources
    _require(_lines(source_run / 'resources.txt') == [str(resources[key]) for key in ('cpus', 'mem_gb', 'wall_time', 'account')],
             'Original run resources differ from frozen bundles')
    return result


def cohort_path(root, category, lock):
    _require(category in CATEGORIES and lock in LOCKS, 'Invalid cohort identity')
    return Path(root) / 'results' / ('decoding_dot_line_loso_inputs_' + category) / (lock + '_w1') / 'cohort.json'


def fold_paths(root, category, lock, subject, direction):
    _require(category in CATEGORIES and lock in LOCKS and direction in DIRECTIONS
             and isinstance(subject, str) and re.fullmatch(r'sub\d+', subject), 'Invalid fold identity')
    name = '{}_{}_w1_{}_sliding_loso_scores_{}.npz'.format(subject, lock, direction, category)
    path = Path(root) / 'results' / ('decoding_dot_line_loso_' + category) / subject / name
    return path, path.with_name(path.stem.replace('_scores_', '_status_') + '.json')


def _completed_claim(root, bundle, lock):
    for subject in bundle['subjects']:
        for direction in DIRECTIONS:
            path, status_path = fold_paths(root, bundle['category'], lock, subject, direction)
            if status_path.exists():
                state = read_json(status_path)
                if state.get('status') in ('done', 'skipped'):
                    return str(status_path)
                if state.get('status') in ('failed', 'running', 'pending', 'error'):
                    continue
            if path.exists():
                try:
                    with np.load(path, allow_pickle=False) as saved:
                        if 'status' in saved and saved['status'].shape == () and saved['status'].item() in ('done', 'skipped'):
                            return str(path)
                except Exception:
                    pass
    return None


def _scalar(saved, key):
    _require(key in saved and np.asarray(saved[key]).shape == (), 'Missing/non-scalar metadata: ' + key)
    return np.asarray(saved[key]).item()


def _equal(actual, expected, name):
    _require(actual is not None and np.array_equal(np.asarray(actual), np.asarray(expected)), 'Metadata/partition mismatch: ' + name)


def _record(path, entry, subject, manifest):
    fields = ('schema', 'category', 'subject', 'lock', 'decode_type', 'preprocessing_json', 'input_fingerprint',
              'y', 'domains', 'sessions', 'trial_keys', 'times', 'ch_names', 'abs1', 'w1')
    try:
        with np.load(path, allow_pickle=False) as saved:
            _require('X' in saved.files and all(key in saved.files for key in fields), 'Missing cache metadata: ' + subject)
            record = {key: saved[key] for key in fields}
        expected = dict(schema=INPUT_SCHEMA, category=manifest['category'], subject=subject, lock=manifest['lock'],
                        decode_type='w1', preprocessing_json=_json(manifest['preprocessing']), input_fingerprint=entry['input_fingerprint'])
        for key, value in expected.items():
            _require(_scalar(record, key) == value, 'Input cache metadata mismatch: {} {}'.format(subject, key))
        labels = record['y']
        _require(labels.ndim == 1 and len(labels) and np.isin(labels, [0, 1]).all(), 'Invalid cached labels: ' + subject)
        for key in ('domains', 'sessions', 'trial_keys'):
            values = record[key]
            _require(values.shape == labels.shape and values.dtype.kind in 'US' and np.all(values != ''), 'Invalid cached ' + key)
        _require(set(record['domains']) == {'dot', 'line'} and len(np.unique(record['trial_keys'])) == len(labels)
                 and all(key.startswith(subject + ':') for key in record['trial_keys']), 'Invalid cached trial/domain identity: ' + subject)
        _require(record['abs1'].shape == labels.shape and np.isfinite(record['abs1']).all()
                 and record['w1'].shape == () and np.isfinite(record['w1'])
                 and np.array_equal(labels, (record['abs1'] >= record['w1']).astype(int)), 'Invalid cached confidence labels: ' + subject)
        _equal(record['times'], manifest['times'], 'cached times')
        _equal(record['ch_names'], manifest['ch_names'], 'cached channels')
        return record
    except ResumeConflict:
        raise
    except Exception as error:
        raise ResumeConflict('Cannot read input cache metadata {}: {}'.format(path, error)) from error


def audit_cohort(root, bundle, lock):
    """Validate a frozen cohort and cache bytes; do not decompress the large X."""
    category = bundle['category']
    path = cohort_path(root, category, lock).resolve()
    if not path.exists():
        completed = _completed_claim(root, bundle, lock)
        _require(completed is None, 'Missing cohort with completed fold; refusing preparation overwrite: ' + str(completed))
        return None
    try:
        manifest = read_json(path)
        required = {'schema', 'category', 'lock', 'load_data', 'decode_type', 'subjects', 'times', 'ch_names',
                    'preprocessing', 'model_config', 'subject_files', 'cohort_id'}
        _require(required.issubset(manifest), 'Missing cohort metadata')
        expected_id = hashlib.sha256(_json({key: value for key, value in manifest.items()
                                           if key not in ('cohort_id', '_path')}).encode('utf-8')).hexdigest()
        _require(manifest['schema'] == COHORT_SCHEMA and manifest['category'] == category
                 and manifest['lock'] == lock and manifest['load_data'] == lock and manifest['decode_type'] == 'w1'
                 and manifest['subjects'] == bundle['subjects'] and manifest['cohort_id'] == expected_id,
                 'Cohort identity/hash mismatch: ' + str(path))
        _require(manifest['model_config'] == _model(bundle['settings'])
                 and manifest['preprocessing'] == bundle['preprocessing'][lock], 'Cohort model/preprocessing differs from frozen jobs')
        times, channels = np.asarray(manifest['times'], float), np.asarray(manifest['ch_names'])
        _require(times.ndim == 1 and len(times) >= 2 and np.isfinite(times).all() and np.all(np.diff(times) > 0), 'Invalid cohort time grid')
        _require(channels.ndim == 1 and len(channels) and channels.dtype.kind in 'US'
                 and len(np.unique(channels)) == len(channels) and np.all(channels != ''), 'Invalid cohort channel order')
        preprocessing = manifest['preprocessing']
        step, crop = 1 / preprocessing['resample_hz'], preprocessing['crop']
        _require(np.allclose(np.diff(times), step, rtol=0, atol=1e-8)
                 and abs(times[0] - crop[0]) <= step / 2 + 1e-8
                 and crop[1] - step - 1e-8 <= times[-1] <= crop[1] + 1e-8, 'Cohort time grid does not cover frozen crop')
        entries = manifest['subject_files']
        _require(isinstance(entries, dict) and set(entries) == set(bundle['subjects']), 'Cohort cache subject set mismatch')
        records = {}
        for subject in bundle['subjects']:
            entry = entries[subject]
            _require(isinstance(entry, dict) and _hash(entry.get('sha256')) and _hash(entry.get('input_fingerprint')),
                     'Missing input SHA/fingerprint: ' + subject)
            relative = Path(entry['file'])
            cache = (path.parent / relative).resolve()
            _require(not relative.is_absolute() and cache.parent == path.parent
                     and relative.name == subject + '_' + entry['input_fingerprint'] + '.npz', 'Unsafe cohort cache path: ' + subject)
            _require(sha256(cache) == entry['sha256'], 'Input cache SHA256 mismatch: ' + subject)
            records[subject] = _record(cache, entry, subject, manifest)
        keys = np.concatenate([records[subject]['trial_keys'] for subject in bundle['subjects']])
        _require(len(np.unique(keys)) == len(keys), 'Overlapping cohort trial identities')
        manifest['_path'] = path
        bundle.setdefault('_cohort_records', {})[manifest['cohort_id']] = records
        return manifest
    except Exception as error:
        completed = _completed_claim(root, bundle, lock)
        protection = '; completed fold exists: ' + completed if completed else ''
        raise ResumeConflict('Invalid cohort {}: {}{}'.format(path, error, protection)) from error


def _auc(labels, margins):
    """Binary ROC AUC via average ranks, including tied decision margins."""
    positive = labels == 1
    n_positive, n_negative = int(positive.sum()), int((~positive).sum())
    values = []
    for column in margins.T:
        _, inverse, counts = np.unique(column, return_inverse=True, return_counts=True)
        ends = np.cumsum(counts)
        ranks = (2 * ends - counts + 1) / 2
        values.append((ranks[inverse][positive].sum() - n_positive * (n_positive + 1) / 2)
                      / (n_positive * n_negative))
    return np.asarray(values)


def audit_fold(root, bundle, lock, subject, direction, cohort):
    """Preserve verified completion; failed/unfinished work is safe to retry."""
    _require(subject in bundle['subjects'], 'Fold subject is outside the frozen bundle')
    path, status_path = fold_paths(root, bundle['category'], lock, subject, direction)
    if not status_path.exists():
        return 'retry'
    state = read_json(status_path)
    status = state.get('status')
    if status in ('failed', 'running', 'pending', 'error'):
        return 'retry'
    _require(status in ('done', 'skipped'), 'Unknown fold status; cannot safely overwrite: ' + str(status_path))
    _require(cohort is not None, 'Completed fold has no valid cohort; refusing to rerun: ' + str(path))
    try:
        current = read_json(cohort_path(root, bundle['category'], lock))
        supplied = {key: value for key, value in cohort.items() if key != '_path'}
        _require(current == supplied, 'Cohort changed after audit: ' + str(path))
        records = bundle.get('_cohort_records', {}).get(cohort['cohort_id'])
        if records is None:
            verified = audit_cohort(root, bundle, lock)
            _require(verified is not None and verified['cohort_id'] == cohort['cohort_id'], 'Unaudited fold cohort')
            records = bundle['_cohort_records'][cohort['cohort_id']]
        identity = dict(schema=FOLD_SCHEMA, category=bundle['category'], sub=subject, load_data=lock,
                        decode_type='w1', direction=direction, cohort_id=cohort['cohort_id'])
        _require(all(state.get(key) == value for key, value in identity.items()) and isinstance(state.get('reason'), str),
                 'Successful fold status/cohort metadata mismatch')
        expected = dict(identity, schema_version=FOLD_SCHEMA, analysis_kind='dot_line_loso_decoding', lock=lock,
                        decode_method='sliding', cohort_file=str(cohort_path(root, bundle['category'], lock).resolve()),
                        model_config_json=_json(cohort['model_config']), preprocessing_json=_json(cohort['preprocessing']),
                        input_sha256_json=_json({s: cohort['subject_files'][s]['sha256'] for s in bundle['subjects']}),
                        status=status, reason=state['reason'])
        arrays = ('cohort_subjects', 'times', 'ch_names', 'target_indices', 'train_subjects', 'train_indices',
                  'train_trial_subjects', 'target_y', 'target_sessions', 'target_trial_keys', 'train_y',
                  'train_trial_keys', 'target_decision', 'scores_test_mean')
        with np.load(path, allow_pickle=False) as archive:
            required = set(expected) | set(arrays)
            _require(required.issubset(archive.files), 'Missing successful fold metadata/arrays')
            saved = {key: archive[key] for key in required}
        for key, value in expected.items():
            _require(_scalar(saved, key) == value, 'Successful fold metadata/cohort mismatch: ' + key)
        _equal(saved.get('cohort_subjects'), bundle['subjects'], 'cohort subjects')
        _equal(saved.get('times'), cohort['times'], 'fold times')
        _equal(saved.get('ch_names'), cohort['ch_names'], 'fold channels')
        source, target = direction.split('_to_')
        target_indices = np.flatnonzero(records[subject]['domains'] == target)
        train_subjects = [s for s in bundle['subjects'] if s != subject]
        train_indices = {s: np.flatnonzero(records[s]['domains'] == source) for s in train_subjects}
        _equal(saved.get('target_indices'), target_indices, 'target indices')
        _equal(saved.get('train_subjects'), train_subjects, 'all other source subjects')
        _equal(saved.get('train_indices'), np.concatenate([train_indices[s] for s in train_subjects]), 'source indices')
        _equal(saved.get('train_trial_subjects'), np.concatenate([np.repeat(s, len(train_indices[s])) for s in train_subjects]), 'source trial subjects')
        for key, field in [('target_y', 'y'), ('target_sessions', 'sessions'), ('target_trial_keys', 'trial_keys')]:
            _equal(saved.get(key), records[subject][field][target_indices], key)
        for key, field in [('train_y', 'y'), ('train_trial_keys', 'trial_keys')]:
            _equal(saved.get(key), np.concatenate([records[s][field][train_indices[s]] for s in train_subjects]), key)
        all_target = set(np.concatenate([records[s]['trial_keys'][records[s]['domains'] == target] for s in bundle['subjects']]))
        _require(subject not in saved['train_subjects'] and not all_target.intersection(saved['train_trial_keys']), 'Target/source trial leakage')
        margins, scores = np.asarray(saved['target_decision']), np.asarray(saved['scores_test_mean'])
        _require(margins.shape == (len(target_indices), len(cohort['times'])) and scores.shape == (len(cohort['times']),),
                 'Invalid successful fold decision/AUC dimensions')
        skip_reason = ''
        for name, labels in [('target', saved['target_y']), ('pooled source', saved['train_y'])]:
            if np.unique(labels).size < 2:
                skip_reason = name + ': single-class label'
                break
        if status == 'skipped':
            _require(skip_reason and state['reason'] == skip_reason and np.isnan(margins).all() and np.isnan(scores).all(),
                     'Invalid successful single-class skip audit')
        else:
            _require(not skip_reason and state['reason'] == '' and np.isfinite(margins).all() and np.isfinite(scores).all()
                     and np.all((scores >= 0) & (scores <= 1)), 'Invalid successful fold finite decision/AUC')
            _require(np.allclose(scores, _auc(saved['target_y'], margins), rtol=0, atol=1e-12), 'Saved target AUC disagrees with decision scores')
        return status
    except Exception as error:
        raise ResumeConflict('Completed {} fold is inconsistent; refusing rerun {}: {}'.format(status, path, error)) from error
