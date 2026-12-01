"""Opt-in 31.0 channel analysis; legacy scores, clusters and patterns are read-only."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import traceback

import numpy as np

import common_settings as CS
import utils

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
CATEGORY = SCRIPT_DIR.name.split('3.decoding_', 1)[1]
SCORE_ROOT = PROJECT_ROOT / 'results' / ('decoding_idsess_' + CATEGORY)
GROUP_ROOT = PROJECT_ROOT / 'results' / ('group_sliding_permutation_cluster_' + CATEGORY)
RESULT_ROOT = PROJECT_ROOT / 'results' / ('decoding_channel_attribution_' + CATEGORY)
FIGURE_ROOT = PROJECT_ROOT / 'figures' / ('decoding_channel_attribution_' + CATEGORY)


def cv_description():
    return (f'StratifiedShuffleSplit(n_splits={CS.DEFAULT_N_SPLITS}, '
            f'test_size={CS.DEFAULT_TEST_SIZE}, random_state={CS.DEFAULT_RANDOM_STATE})')


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def array_hash(values):
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256(str((array.shape, array.dtype.str)).encode('utf-8'))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _scalar(bundle, key):
    if key not in bundle or np.asarray(bundle[key]).size != 1:
        raise ValueError(f'Missing or nonscalar metadata: {key}')
    return np.asarray(bundle[key]).reshape(-1)[0].item()


def validate_reference(bundle, request, times, *, n_trials):
    """Reject a different label/preprocessing/CV dataset before interpreting it."""
    direction_keys = set()
    if request.get('decode_type') == 'w1':
        _confidence_reference_rule(bundle, request)
        direction_keys = {'label_definition', 'confidence_label_schema', 'positive_class',
                          'positive_class_value', 'negative_class', 'negative_class_value'}
    for key, expected in request.items():
        if key in direction_keys:
            continue  # Validated against the actual saved fit direction below.
        if key not in bundle:
            raise ValueError(f'Original score file lacks {key}; use matching current 3.0 results')
        observed = np.asarray(bundle[key])
        wanted = np.asarray(expected)
        if (observed.shape != wanted.shape or
                (not np.allclose(observed, wanted, rtol=0., atol=1e-10)
                 if wanted.dtype.kind in 'iufb' else not np.array_equal(observed, wanted))):
            raise ValueError(f'Original score metadata differs: {key}')
    if _scalar(bundle, 'n_trials') != n_trials:
        raise ValueError('Original score n_trials differs from the current aligned EEG')
    if _scalar(bundle, 'cv_description') != cv_description():
        raise ValueError('Original score CV settings differ')
    scores = np.asarray(bundle.get('scores_raw'), dtype=float)
    original_times = np.asarray(bundle.get('times'), dtype=float)
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or not times.size or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or original_times.shape != times.shape
            or not np.allclose(original_times, times, rtol=0., atol=1e-9)):
        raise ValueError('Original score time axis differs from current EEG/group')
    if (scores.shape != (CS.DEFAULT_N_SPLITS, len(times))
            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))):
        raise ValueError('Invalid original AUC fold/time array')
    if 'scores_mean' in bundle and not np.allclose(
            np.asarray(bundle['scores_mean']), scores.mean(axis=0), rtol=0., atol=1e-10):
        raise ValueError('Original scores_mean disagrees with scores_raw')
    return scores


def _confidence_reference_rule(bundle, request):
    """Allow an explicit old fit direction, with the exact same saved w1 suffix."""
    output_rule = str(request['label_definition'])
    fit_rule = str(_scalar(bundle, 'label_definition'))
    if utils.confidence_rule_polarity(output_rule) != 'high_ge':
        raise ValueError('Requested confidence output must be high >= w1')
    polarity = utils.confidence_rule_polarity(fit_rule)
    expected_rule = output_rule.replace('>=', '<', 1) if polarity == 'legacy_low_lt' else output_rule
    normalize = lambda text: re.sub(r'\s+', '', str(text)).lower()
    if normalize(fit_rule) != normalize(expected_rule):
        raise ValueError('Original confidence rule/subject w1 differs from current aligned labels')
    # New fields are derived direction metadata. Missing legacy fields are not
    # invented as source provenance; contradictory existing fields are rejected.
    expected = dict(positive_class='low' if polarity == 'legacy_low_lt' else 'high',
                    negative_class='high' if polarity == 'legacy_low_lt' else 'low',
                    positive_class_value=1, negative_class_value=0)
    for key, value in expected.items():
        if key in bundle and _scalar(bundle, key) != value:
            raise ValueError('Original confidence direction metadata conflicts: '+key)
    if 'confidence_label_schema' in bundle:
        if (polarity == 'legacy_low_lt'
                or _scalar(bundle, 'confidence_label_schema') != CS.CONFIDENCE_LABEL_SCHEMA):
            raise ValueError('Original confidence label schema conflicts with its rule')
    return fit_rule, polarity


def assert_baseline_matches(baseline_auc, original_scores, selected_indices):
    expected = np.asarray(original_scores)[:, selected_indices]
    actual = np.asarray(baseline_auc)
    if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=0., atol=1e-10):
        difference = (float(np.max(np.abs(actual - expected)))
                      if actual.shape == expected.shape else 'shape mismatch')
        raise ValueError(f'Recomputed baseline AUC does not match original 3.0 folds '
                         f'(max difference={difference}); check data, labels and model. '
                         'No channel result is accepted.')


def assert_safe_output_roots(result_dir, figure_dir, protected_roots):
    for output in (Path(result_dir).resolve(), Path(figure_dir).resolve()):
        for protected in map(lambda p: Path(p).resolve(), protected_roots):
            if output == protected or output in protected.parents or protected in output.parents:
                raise ValueError(f'Output paths overlap a protected input/legacy root: {output} / {protected}')


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Different subject-stage processes may write the same common provenance.
    with tempfile.NamedTemporaryFile(mode='w', dir=str(path.parent), prefix=path.name + '.',
                                     suffix='.tmp', delete=False, encoding='utf-8', newline='\n') as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        except BaseException:
            handle.close()
            temporary.unlink()
            raise
    try:
        # Windows can briefly deny replacement while another atomic rename is
        # completing. Linux subject jobs do not need this compatibility retry.
        for attempt in range(8):
            try:
                os.replace(str(temporary), str(path))
                break
            except PermissionError:
                if os.name != 'nt' or attempt == 7:
                    raise
                time.sleep(.01 * (attempt + 1))
    finally:
        if temporary.exists():
            temporary.unlink()


def read_completed_subject(path, status, fingerprint):
    if (status.get('status') != 'done' or status.get('config_fingerprint') != fingerprint
            or not Path(path).is_file() or status.get('artifact_sha256') != file_hash(path)):
        raise ValueError(f'Missing, stale or incomplete subject channel result: {path}; rerun subject stage')
    bundle = _read_npz(path)
    if _scalar(bundle, 'config_fingerprint') != fingerprint:
        raise ValueError(f'Subject artifact configuration differs: {path}')
    return bundle


def build_arg_parser():
    parser = argparse.ArgumentParser(description=(
        '31.0 opt-in channel analysis for standard sliding only. Uses validated 4.0 '
        'significant windows and exact cohort. All channel summaries are descriptive.'))
    parser.add_argument('--channel-analysis', action='store_true', help='Select this new 31.0 mode.')
    parser.add_argument('--stage', choices=('all', 'subject', 'group'), default='all',
                        help='all: compute subjects then summarize; group: reuse completed subject artifacts.')
    parser.add_argument('--subject', help='Optional subXX for --stage subject; otherwise use the full 4.0 cohort.')
    parser.add_argument('--load-data', choices=('s1','r1','s2'), default='r1')
    parser.add_argument('--decode-type', choices=('acc1','acc2','w1'), default='acc1')
    parser.add_argument('--all-conditions', action='store_true', help='Run the standard nine lock/target combinations.')
    parser.add_argument('--score-root', default=str(SCORE_ROOT))
    parser.add_argument('--group-root', default=str(GROUP_ROOT))
    parser.add_argument('--result-dir', default=str(RESULT_ROOT), help='New output root; condition/subject subdirectories are added.')
    parser.add_argument('--figure-dir', default=str(FIGURE_ROOT))
    parser.add_argument('--n-repeats', type=int, default=20, help='Held-out channel permutations per split (default: 20).')
    parser.add_argument('--montage', default='standard_1020')
    return parser


def conditions(args):
    if args.all_conditions:
        return [(lock, target) for lock in ('s1','r1','s2') for target in ('acc1','acc2','w1')]
    return [(args.load_data, args.decode_type)]


def load_selection(args, lock, target):
    """Reuse 31.0's strict CSV/NPZ/summary consistency check, then load 4.0 data."""
    path = SCRIPT_DIR / '31.0.group_pattern_topomaps.py'
    spec = importlib.util.spec_from_file_location('pattern_selection_' + CATEGORY, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    selected = module.load_significant_group_clusters(argparse.Namespace(
        legacy_discovery=False, pattern='patterns', group_root=args.group_root,
        input_root=str(module.INPUT_ROOT), load_data=lock, decode_type=target, decode_method='sliding'))
    group = _read_npz(selected['group_npz'])
    data = np.asarray(group.get('data'), dtype=float)
    if (data.shape != (len(selected['subjects']), len(selected['times']))
            or not np.isfinite(data).all() or np.any((data < 0) | (data > 1))):
        raise ValueError('4.0 NPZ lacks valid original subject AUC data; rerun the matching 4.0')
    selected['data'] = data
    return selected


def _score_path(args, subject, lock, target):
    return Path(args.score_root) / subject / f'{subject}_{lock}_{target}_sliding_scores_{CATEGORY}.npz'


def _configuration(args, selection):
    config = dict(schema='channel-attribution-cli-v1', category=CATEGORY,
                  condition=selection['condition'], subjects=selection['subjects'],
                  intervals=selection['intervals'], times=selection['times'].tolist(),
                  n_repeats=args.n_repeats, n_splits=CS.DEFAULT_N_SPLITS,
                  test_size=CS.DEFAULT_TEST_SIZE, random_state=CS.DEFAULT_RANDOM_STATE,
                  c_value=CS.DEFAULT_LOGREG_C, max_iter=CS.DEFAULT_MAX_ITER,
                  software_versions={name: version(name) for name in ('numpy','scipy','scikit-learn','mne')},
                  source_hashes={key: file_hash(selection[key])
                                 for key in ('summary_csv','clusters_csv','group_npz')},
                  code_hashes={name: file_hash(SCRIPT_DIR/name) for name in
                               ('channel_attribution.py','channel_attribution_cli.py',
                                'channel_attribution_group.py','31.0.group_pattern_topomaps.py',
                                'utils.py','common_settings.py','eeg_baseline.py')})
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode('utf-8')).hexdigest()
    return config, fingerprint


def _check_group_curve(scores, selection, subject):
    row = selection['subjects'].index(subject)
    if not np.allclose(scores.mean(axis=0), selection['data'][row], rtol=0., atol=1e-10):
        raise ValueError(f'{subject}: current 3.0 scores differ from the data used by 4.0; '
                         'rerun matching 4.0 before selecting channel-analysis windows')


def _run_subject(args, selection, config, fingerprint, subject, lock, target, indices, folder):
    from channel_attribution import compute_channel_attribution, orient_confidence_output
    subject_dir = folder / subject
    path = subject_dir / f'{subject}_{lock}_{target}_channel_attribution_{CATEGORY}.npz'
    status_path = subject_dir / f'status_{CATEGORY}.json'
    status = dict(status='pending', subject=subject, config_fingerprint=fingerprint)
    _write_json(status_path, status)
    try:
        score_path = _score_path(args, subject, lock, target)
        original_score_hash = file_hash(score_path)
        reference = _read_npz(score_path)
        request = utils.resolve_decoding_request(subject, lock, target, 'sliding')
        data = utils.load_selected_subject(subject, request)
        epochs = data['epochs']
        X = epochs.get_data(copy=False)
        y, label_definition = utils.select_sliding_label(data['beh_aligned'], request, data['w1'])
        request = dict(request, label_definition=label_definition)
        scores = validate_reference(reference, request, epochs.times, n_trials=len(y))
        fit_y = y
        if target == 'w1':
            fit_rule, polarity = _confidence_reference_rule(reference, request)
            fit_y = 1-y if polarity == 'legacy_low_lt' else y
        for key, current in (('behavior_sessions', data['behavior_sessions']), ('eeg_sessions', data['keep_sessions'])):
            if key not in reference or not np.array_equal(np.asarray(reference[key], dtype=str),
                                                         np.asarray(current, dtype=str)):
                raise ValueError(f'Original {key} differs from current EEG alignment')
        if not np.allclose(epochs.times, selection['times'], rtol=0., atol=1e-9):
            raise ValueError('Current EEG times differ from 4.0 group times')
        _check_group_curve(scores, selection, subject)
        print(f'[START] {subject} {selection["condition"]}: {len(y)} trials, '
              f'{len(indices)} selected times, {CS.DEFAULT_N_SPLITS} splits, {args.n_repeats} repeats', flush=True)
        result = compute_channel_attribution(
            X[:, :, indices], fit_y, epochs.times[indices], epochs.ch_names,
            n_splits=CS.DEFAULT_N_SPLITS, test_size=CS.DEFAULT_TEST_SIZE,
            random_state=CS.DEFAULT_RANDOM_STATE, n_repeats=args.n_repeats,
            c_value=CS.DEFAULT_LOGREG_C, max_iter=CS.DEFAULT_MAX_ITER,
            progress=lambda *values: print(f'[CV] {subject} {selection["condition"]}: '
                                          + ' '.join(map(str, values)), flush=True))
        assert_baseline_matches(result['baseline_auc'], scores, indices)
        if target == 'w1':
            result = orient_confidence_output(result, fit_label_definition=fit_rule,
                output_label_definition=label_definition, fit_labels=fit_y, output_labels=y)
        if file_hash(score_path) != original_score_hash or _configuration(args, selection)[1] != fingerprint:
            raise ValueError('Source score/group/code changed during fitting; rerun the channel analysis')
        result.update(request, subject=subject, condition=selection['condition'],
                      config_fingerprint=fingerprint, config_json=json.dumps(config, sort_keys=True),
                      original_score_sha256=original_score_hash, selected_indices=indices,
                      behavior_sessions=np.asarray(data['behavior_sessions'], dtype=str),
                      eeg_sessions=np.asarray(data['keep_sessions'], dtype=str),
                      labels_sha256=array_hash(y), eeg_sha256=array_hash(X),
                      fit_labels_sha256=array_hash(fit_y),
                      original_score_path=str(score_path), cv_description=cv_description(),
                      baseline_match_max_abs=np.max(np.abs(result['baseline_auc'] - scores[:, indices])))
        positions = np.array([channel['loc'][:3] for channel in epochs.info['chs']])
        if np.isfinite(positions).all() and np.any(positions):
            result['ch_pos'] = positions
        subject_dir.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.npz.tmp')
        with temporary.open('wb') as handle:
            np.savez_compressed(handle, **result)
        temporary.replace(path)
        status.update(status='done', artifact_sha256=file_hash(path),
                      original_score_sha256=file_hash(score_path), artifact=str(path))
        _write_json(status_path, status)
        print(f'[DONE] {path}', flush=True)
    except BaseException as error:
        status.update(status='error', error=str(error) or type(error).__name__)
        _write_json(status_path, status)
        raise


def _run_group(args, selection, fingerprint, folder, lock, target):
    from channel_attribution_group import summarize_channel_attribution, write_group_outputs
    from channel_attribution import validate_confidence_output
    if _configuration(args, selection)[1] != fingerprint:
        raise ValueError('Source group/code changed; rerun channel subject stages with matching 4.0 results')
    bundles = []
    for subject in selection['subjects']:
        subject_dir = folder / subject
        path = subject_dir / f'{subject}_{lock}_{target}_channel_attribution_{CATEGORY}.npz'
        with (subject_dir / f'status_{CATEGORY}.json').open(encoding='utf-8') as handle:
            status = json.load(handle)
        bundle = read_completed_subject(path, status, fingerprint)
        score_path = _score_path(args, subject, lock, target)
        if status.get('original_score_sha256') != file_hash(score_path):
            raise ValueError(f'{subject}: original scores changed; rerun channel subject stage')
        reference = _read_npz(score_path)
        if target == 'w1':
            proof = validate_confidence_output(bundle)
            if proof['fit_label_definition'] != _scalar(reference, 'label_definition'):
                raise ValueError(f'{subject}: confidence fit rule differs from original score source')
        _check_group_curve(np.asarray(reference['scores_raw']), selection, subject)
        if (_scalar(bundle, 'subject') != subject or _scalar(bundle, 'condition') != selection['condition']
                or _scalar(bundle, 'original_score_sha256') != status['original_score_sha256']):
            raise ValueError(f'{subject}: artifact identity/provenance differs')
        indices = np.asarray(bundle['selected_indices'], dtype=int)
        if (indices.ndim != 1 or not len(indices) or np.any(np.diff(indices) <= 0)
                or indices[0] < 0 or indices[-1] >= len(selection['times'])
                or not np.array_equal(np.asarray(bundle['times']), selection['times'][indices])):
            raise ValueError(f'{subject}: invalid saved selected time indices')
        assert_baseline_matches(bundle['baseline_auc'], reference['scores_raw'], indices)
        bundles.append(bundle)
    result = summarize_channel_attribution(bundles, selection['intervals'], expected_subjects=selection['subjects'])
    paths = write_group_outputs(result, folder / 'group', Path(args.figure_dir) / selection['condition'],
                               category=CATEGORY, condition=selection['condition'], montage=args.montage)
    print(f'[GROUP DONE] {selection["condition"]}: {paths}', flush=True)


def run_condition(args, lock, target):
    condition = f'{lock}_{target}_sliding'
    folder = Path(args.result_dir) / condition
    report_name = (f'analysis_status_subject_{args.subject}_{CATEGORY}.json'
                   if args.stage == 'subject' and args.subject else f'analysis_status_{CATEGORY}.json')
    report_path = folder / report_name
    status = dict(status='pending', condition=condition, stage=args.stage, group_complete=False)
    _write_json(report_path, status)
    if args.stage == 'subject':
        # Any subject rerun makes previously exported group tables stale until
        # the exact cohort has been validated and summarized again.
        _write_json(folder / f'analysis_status_{CATEGORY}.json', dict(
            status='stale', condition=condition, stage='subject', group_complete=False,
            reason='Subject stage started; rerun the group stage after all subjects finish.'))
    try:
        selection = load_selection(args, lock, target)
        if not selection['intervals']:
            status.update(status='no_significant_clusters', subjects=selection['subjects'])
            _write_json(report_path, status)
            print(f'[SKIP] {condition}: no significant 4.0 clusters', flush=True)
            return status['status']
        if args.subject and args.subject not in selection['subjects']:
            raise ValueError(f'{args.subject} is not in the matching 4.0 cohort')
        config, fingerprint = _configuration(args, selection)
        _write_json(folder / f'provenance_{CATEGORY}.json', dict(config, config_fingerprint=fingerprint))
        mask = np.zeros(len(selection['times']), dtype=bool)
        for interval in selection['intervals']:
            mask |= ((selection['times'] >= interval['tmin'] - 1e-9) &
                     (selection['times'] <= interval['tmax'] + 1e-9))
        indices = np.flatnonzero(mask)
        if args.stage in ('subject', 'all'):
            subjects = [args.subject] if args.subject else selection['subjects']
            failures = []
            for subject in subjects:
                try:
                    _run_subject(args, selection, config, fingerprint, subject, lock, target, indices, folder)
                except Exception as error:
                    failures.append(subject)
                    print(f'[ERROR] {condition} {subject}: {error}', flush=True)
                    traceback.print_exc()
            if failures:
                raise RuntimeError(f'Incomplete channel subjects: {", ".join(failures)}. '
                                   'Group summaries require the exact complete 4.0 cohort.')
        if args.stage in ('group', 'all'):
            _run_group(args, selection, fingerprint, folder, lock, target)
        status.update(status='done', config_fingerprint=fingerprint,
                      group_complete=args.stage in ('group','all'))
        _write_json(report_path, status)
        return 'done'
    except BaseException as error:
        status.update(status='error', error=str(error) or type(error).__name__)
        _write_json(report_path, status)
        raise


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.subject and args.stage != 'subject':
        parser.error('--subject requires --stage subject; group summaries always use the exact full cohort')
    if args.subject:
        utils.resolve_decoding_request(args.subject, args.load_data, args.decode_type, 'sliding')
    if args.n_repeats < 1:
        parser.error('--n-repeats must be positive')
    protected = [args.score_root, args.group_root, CS.CLEAN_EEG_ROOT, CS.BEHAVIOR_DIR]
    for category in ('discrete', 'nondiscrete'):
        for base in ('results', 'figures'):
            for name in ('decoding_idsess_', 'decoding_pattern_topomaps_', 'group_sliding_permutation_cluster_'):
                protected.append(PROJECT_ROOT/base/(name + category))
    assert_safe_output_roots(args.result_dir, args.figure_dir, protected)
    errors = []
    for lock, target in conditions(args):
        try:
            run_condition(args, lock, target)
        except Exception as error:
            errors.append(f'{lock}_{target}: {error}')
            print(f'[ERROR] {lock}_{target}: {error}', flush=True)
    if errors:
        raise RuntimeError('Channel analyses failed: ' + '; '.join(errors))
    return 0


if __name__ == '__main__':
    sys.exit(main())
