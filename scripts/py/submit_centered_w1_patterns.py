"""Refit centered w1 patterns only, then redraw the existing significant clusters.

Original ROC AUC scores, group statistics and saved behavior are read-only inputs.
Run this script with the existing decoding Python; no environment is installed or
activated, and every job executes an immutable source snapshot.
"""
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

import numpy as np


SOURCES = ('3.0.single_subject_sliding_all.py', '31.0.group_pattern_topomaps.py',
           'common_settings.py', 'utils.py', 'eeg_baseline.py', 'generalization.py')
SCHEMA = 'centered-haufe-fixed-logreg-v2'
TRANSFORM = 'sample_covariance_X_times_sensor_filter_no_mean'
FIT_SCOPE = 'all_trials_per_timepoint'
VISUALIZATION_SCHEMA = 'sliding-haufe-sustained-sign-v1'
SAMPLING_STEP_MS = 10.0
CHANNEL_MARKER_SEMANTICS = 'white=positive_all_interval_samples;black=negative_all_interval_samples'
CHANNEL_CORRECTION_SCOPE = 'all nondegenerate channel × fitted-time cells in this condition, two-sided max-|t|'
CHANNEL_PERSISTENCE_RULE = 'corrected p < alpha and same mean sign at every fitted sample in the selected interval'


def _require_discrete(plan, category=None):
    """Reject legacy mixed-category plans before code imports or output writes."""
    categories = plan.get('categories', ['discrete'])
    tasks = plan.get('tasks', {})
    if (not categories or any(value != 'discrete' for value in categories)
            or (category is not None and category != 'discrete')
            or any(task.get('category') != 'discrete'
                   for stage in ('subject', 'group') for task in tasks.get(stage, []))):
        raise ValueError('Centered sustained pattern execution accepts discrete only; recreate legacy nondiscrete plans')


def _channel_options(plan):
    options = dict(n_permutations=10000, alpha=.05, seed=12345)
    frozen = plan.get('channel_statistics', {})
    if not isinstance(frozen, dict) or set(frozen).difference(options):
        raise ValueError('Invalid frozen channel statistical options')
    options.update(frozen)
    permutations, alpha, seed = options['n_permutations'], options['alpha'], options['seed']
    if (isinstance(permutations, bool) or not isinstance(permutations, int) or permutations < 2
            or isinstance(alpha, bool) or not isinstance(alpha, (int, float))
            or not np.isfinite(alpha) or not 0 < alpha < 1
            or isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32):
        raise ValueError('Use at least 2 channel permutations, alpha between 0 and 1, and an unsigned 32-bit seed')
    return options


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def command(args):
    result = subprocess.run([str(arg) for arg in args], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    if result.returncode:
        raise RuntimeError('Command failed: '+shlex.join([str(arg) for arg in args])+'\n'+result.stderr)
    return result.stdout.strip()


def ensure_no_active_jobs():
    rows = command(['squeue', '-a', '-h', '-r', '-u', os.environ.get('USER', ''), '-o', '%F|%i|%j|%T'])
    active = []
    for line in rows.splitlines():
        fields = line.split('|')
        if len(fields) != 4:
            raise RuntimeError('Unexpected queue record: '+line)
        if (fields[2] in ('w1-patterns', 'w1-pattern-group', 'conf-ge-single', 'conf-ge-channel')
                or re.fullmatch(r'group-replot(?:-all|-v\d+)?', fields[2])):
            active.append(line)
    if active:
        raise RuntimeError('Pattern/source jobs are active; no jobs submitted:\n'+'\n'.join(active))


def _rows(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def _integer(value, name):
    number = float(value)
    if not np.isfinite(number) or not number.is_integer():
        raise ValueError('Invalid group '+name)
    return int(number)


def read_condition(root, category, lock):
    """Mirror 31's successful-summary/NPZ/cluster checks without importing MNE."""
    condition = lock+'_w1_sliding'
    group = Path(root)/'results'/('group_sliding_permutation_cluster_'+category)
    paths = dict(summary=group/(condition+'_summary_'+category+'.csv'),
                 clusters=group/condition/(condition+'_clusters_'+category+'.csv'),
                 npz=group/condition/(condition+'_group_cluster_perm_'+category+'.npz'))
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing 4.0 outputs (not recomputed): '+', '.join(missing))
    source_hashes = {str(path): sha256(path) for path in paths.values()}
    summary = _rows(paths['summary'])
    required = {'condition', 'status', 'n_subjects', 'subjects', 'n_clusters', 'n_sig_clusters_p05', 'min_cluster_p'}
    if len(summary) != 1 or not required.issubset(summary[0]):
        raise ValueError('Incomplete 4.0 summary: '+str(paths['summary']))
    summary = summary[0]
    if summary['condition'] != condition or summary['status'].strip().lower() != 'done':
        raise ValueError('4.0 condition/status is not successful: '+condition)
    with np.load(paths['npz'], allow_pickle=False) as saved:
        if not {'condition', 'subjects', 'times', 'cluster_p_values', 'alpha', 'data'}.issubset(saved.files):
            raise ValueError('Missing 4.0 group metadata: '+condition)
        if str(saved['condition'].item()) != condition:
            raise ValueError('4.0 NPZ condition mismatch')
        subjects = np.asarray(saved['subjects']).astype(str)
        times = np.asarray(saved['times'], float)
        probabilities = np.asarray(saved['cluster_p_values'], float)
        alpha = float(saved['alpha'])
        curves = np.asarray(saved['data'], float)
    if (subjects.ndim != 1 or len(subjects) < 2 or len(set(subjects)) != len(subjects)
            or any(re.fullmatch(r'sub\d+', subject) is None for subject in subjects)
            or _integer(summary['n_subjects'], 'subject count') != len(subjects)):
        raise ValueError('Invalid 4.0 subjects')
    declared = [value.strip() for value in summary['subjects'].split(',')]
    if len(declared) != len(subjects) or len(set(declared)) != len(declared) or set(declared) != set(subjects):
        raise ValueError('4.0 summary and NPZ subject sets differ')
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Invalid 4.0 time axis')
    if curves.shape != (len(subjects), len(times)) or not np.isfinite(curves).all() or np.any((curves < 0) | (curves > 1)):
        raise ValueError('Invalid 4.0 subject AUC curves')
    if (probabilities.ndim != 1 or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1)) or not 0 < alpha < 1):
        raise ValueError('Invalid 4.0 cluster probabilities')
    if (_integer(summary['n_clusters'], 'cluster count') != len(probabilities)
            or _integer(summary['n_sig_clusters_p05'], 'significant count') != int((probabilities < alpha).sum())):
        raise ValueError('4.0 summary cluster counts differ')
    minimum = float(summary['min_cluster_p']) if summary['min_cluster_p'] else float('nan')
    if ((len(probabilities) and not np.isclose(minimum, probabilities.min(), rtol=1e-9, atol=1e-12))
            or (not len(probabilities) and not np.isnan(minimum))):
        raise ValueError('4.0 minimum cluster p differs')
    clusters = _rows(paths['clusters'])
    if len(clusters) != len(probabilities):
        raise ValueError('4.0 CSV/NPZ cluster counts differ')
    intervals, seen = [], set()
    for row in clusters:
        index = _integer(row['cluster_index'], 'index')
        start, end = _integer(row['start_index'], 'start'), _integer(row['end_index'], 'end')
        count = _integer(row['n_timepoints'], 'timepoint count')
        if (index in seen or not 0 <= index < len(probabilities) or not 0 <= start <= end < len(times)
                or count != end-start+1):
            raise ValueError('Invalid 4.0 cluster indices')
        seen.add(index)
        if (not np.isclose(float(row['cluster_p']), probabilities[index], rtol=1e-9, atol=1e-12)
                or not np.isclose(float(row['start_time']), times[start], rtol=0, atol=1e-9)
                or not np.isclose(float(row['end_time']), times[end], rtol=0, atol=1e-9)):
            raise ValueError('4.0 CSV/NPZ cluster values differ')
        if probabilities[index] < alpha:
            intervals.append(dict(cluster_index=index, tmin=float(times[start]), tmax=float(times[end]),
                                  cluster_p=float(probabilities[index])))
    intervals.sort(key=lambda row: (row['tmin'], row['cluster_index']))
    if any(sha256(path) != source_hashes[str(path)] for path in paths.values()):
        raise RuntimeError('4.0 statistics changed during preflight validation')
    return dict(category=category, lock=lock, condition=condition, subjects=subjects.tolist(),
                times=times.tolist(), intervals=intervals, alpha=alpha, group_data=curves.tolist(),
                sources={key: str(value) for key, value in paths.items()}, source_hashes=source_hashes)


def make_plan(root, *, locks=('s1', 'r1', 's2'), categories=('discrete',), parallel=8,
              channel_permutations=10000, channel_alpha=.05, channel_seed=12345):
    root = Path(root).resolve()
    if parallel < 1 or not locks or not categories or len(set(locks)) != len(locks) or len(set(categories)) != len(categories):
        raise ValueError('Select unique nonempty conditions and a positive parallel limit')
    if any(lock not in ('s1', 'r1', 's2') for lock in locks) or any(category != 'discrete' for category in categories):
        raise ValueError('Unknown category/lock')
    channel_statistics = _channel_options(dict(channel_statistics=dict(
        n_permutations=channel_permutations, alpha=channel_alpha, seed=channel_seed)))
    tasks, skips, protected = dict(subject=[], group=[]), [], {}
    for category in categories:
        for lock in locks:
            try:
                selected = read_condition(root, category, lock)
            except FileNotFoundError as error:
                skips.append(dict(category=category, lock=lock, reason=str(error)))
                continue
            protected.update(selected.pop('source_hashes'))
            absent = []
            for subject_index, subject in enumerate(selected['subjects']):
                core = subject+'_'+lock+'_w1_sliding'
                folder = root/'results'/('decoding_idsess_'+category)/subject
                score = folder/(core+'_scores_'+category+'.npz')
                behavior = folder/(core+'_behavior_'+category+'.csv')
                if score.is_file():
                    protected[str(score)] = sha256(score)
                    with np.load(score, allow_pickle=False) as saved:
                        if not {'scores_raw', 'times'}.issubset(saved.files):
                            raise ValueError('Original AUC file lacks raw fold scores/time: '+str(score))
                        raw = np.asarray(saved['scores_raw'], float)
                        times = np.asarray(saved['times'], float)
                        expected = np.asarray(selected['group_data'][subject_index], float)
                        if (raw.ndim != 2 or not len(raw) or raw.shape[1] != len(selected['times'])
                                or not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1))
                                or times.shape != (len(selected['times']),)
                                or not np.allclose(times, selected['times'], rtol=0, atol=1e-12)
                                or not np.allclose(raw.mean(axis=0), expected, rtol=0, atol=1e-12)):
                            raise ValueError('Current subject AUC curve differs from saved 4.0 data: '+str(score)
                                             +'; deliberately update 4.0 before pattern plotting; no AUC/group recomputation is performed here')
                        if 'scores_mean' in saved.files and (saved['scores_mean'].shape != expected.shape
                                or not np.allclose(saved['scores_mean'], expected, rtol=0, atol=1e-12)):
                            raise ValueError('Saved AUC mean differs from raw fold scores/4.0 data: '+str(score))
                    if sha256(score) != protected[str(score)]:
                        raise RuntimeError('Original AUC changed during preflight: '+str(score))
                else:
                    absent.append(str(score))
                protected[str(behavior)] = sha256(behavior) if behavior.is_file() else None
            if absent:
                skips.append(dict(category=category, lock=lock,
                    reason='Missing original AUC scores; no AUC recomputation: '+', '.join(absent)))
                continue
            selected.pop('group_data')
            selected['source_auc_rows_verified'] = True
            tasks['group'].append(selected)
            if selected['intervals']:
                for subject in selected['subjects']:
                    tasks['subject'].append(dict(category=category, lock=lock, subject=subject,
                        condition=selected['condition'], times=selected['times']))
            else:
                skips.append(dict(category=category, lock=lock, reason='No significant clusters: no subject fits; 31 will clear stale maps and report SKIP'))
    return dict(schema='centered-w1-pattern-submit-v1', root=str(root), python=sys.executable,
                parallel=parallel, categories=list(categories), locks=list(locks), tasks=tasks,
                skips=skips, protected_sha256=protected, channel_statistics=channel_statistics)


def snapshot(plan, work):
    _require_discrete(plan)
    work = Path(work)
    destination = work/'snapshot'
    destination.mkdir()
    shutil.copy2(Path(__file__), destination/'submit_centered_w1_patterns.py')
    for category in plan['categories']:
        folder = destination/('3.decoding_'+category)
        folder.mkdir()
        source = Path(plan['root'])/'scripts/py'/folder.name
        for name in SOURCES:
            if not (source/name).is_file():
                raise FileNotFoundError('Missing snapshot dependency: '+str(source/name))
            shutil.copy2(source/name, folder/name)
    plan['snapshot_sha256'] = {}
    for path in sorted(destination.rglob('*.py')):
        compile(path.read_text(encoding='utf-8-sig'), str(path), 'exec')
        plan['snapshot_sha256'][path.relative_to(work).as_posix()] = sha256(path)


def verify_unchanged(plan, work):
    for name, expected in plan['snapshot_sha256'].items():
        if sha256(Path(work)/name) != expected:
            raise RuntimeError('Snapshot source SHA256 changed: '+name)
    for name, expected in plan['protected_sha256'].items():
        path = Path(name)
        if expected is None:
            if path.exists():
                raise RuntimeError('Protected behavior source appeared after planning: '+name)
        elif not path.is_file() or sha256(path) != expected:
            raise RuntimeError('Original scientific source SHA256 changed: '+name)


def write_workers(plan, work):
    _require_discrete(plan)
    work = Path(work)
    with (work/'task_index.tsv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t'); writer.writerow(['stage', 'index', 'category', 'lock', 'subject'])
        for stage in ('subject', 'group'):
            (work/'logs'/stage).mkdir(parents=True, exist_ok=True)
            (work/'markers'/stage).mkdir(parents=True, exist_ok=True)
            for index, task in enumerate(plan['tasks'][stage]):
                writer.writerow([stage, index, task['category'], task['lock'], task.get('subject', '-')])
            args = [plan['python'], '-u', str(work/'snapshot/submit_centered_w1_patterns.py'),
                    '--worker', str(work/'plan.json'), '--stage', stage, '--index']
            text = '#!/bin/bash -l\nset -eo pipefail\n'
            text += 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1\n'
            text += 'exec '+shlex.join(args)+' "${SLURM_ARRAY_TASK_ID:?Missing array task index}"\n'
            with (work/('run_'+stage+'.sh')).open('w', encoding='utf-8', newline='\n') as handle:
                handle.write(text)
    with (work/'skipped_conditions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['category', 'lock', 'reason']); writer.writeheader(); writer.writerows(plan['skips'])


def submit_plan(plan, work):
    _require_discrete(plan)
    work, ids, dependency = Path(work), {}, None
    for stage, name in (('subject', 'w1-patterns'), ('group', 'w1-pattern-group')):
        count = len(plan['tasks'][stage])
        if not count:
            continue
        args = ['sbatch', '--parsable', '--job-name='+name,
                '--array=0-{}%{}'.format(count-1, plan['parallel']), '--account=ChenQi_13',
                '--nodes=1', '--ntasks=1', '--cpus-per-task=1', '--mem=16G', '--time=100:00:00',
                '--chdir='+str(work), '--output='+str(work/'logs'/stage/'out_%A_%a.log'),
                '--error='+str(work/'logs'/stage/'err_%A_%a.log')]
        if dependency:
            args.append('--dependency=afterok:'+dependency)
        args.append(str(work/('run_'+stage+'.sh')))
        job = command(args).split(';', 1)[0]
        if re.fullmatch(r'[0-9]+', job) is None:
            raise RuntimeError('Invalid sbatch response: '+job)
        ids[stage], dependency = job, job
        with (work/'job_ids.txt').open('a', encoding='utf-8') as stream:
            stream.write(stage+'='+job+'\n')
        (Path(plan['root'])/'scripts/py/latest_centered_w1_patterns_run.txt').write_text(str(work)+'\n', encoding='utf-8')
        print('Submitted {}: {} tasks, Job ID {}'.format(stage, count, job), flush=True)
    return ids


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def category_context(plan, work, category):
    """Frozen code imports; real working directory and absolute scientific roots."""
    _require_discrete(plan, category)
    root = Path(plan['root'])
    folder = Path(work)/'snapshot'/('3.decoding_'+category)
    names = ('common_settings', 'utils', 'eeg_baseline', 'generalization')
    saved = {name: sys.modules.get(name) for name in names}
    old_path, old_cwd, old_argv = list(sys.path), Path.cwd(), list(sys.argv)
    try:
        for name in names:
            sys.modules.pop(name, None)
        sys.path.insert(0, str(folder))
        os.chdir(str(root/'scripts/py'/('3.decoding_'+category)))
        cs = _load_module(folder/'common_settings.py', 'common_settings')
        for key, value in dict(PROJECT_ROOT=root, DATA_ROOT=root/'data', CLEAN_EEG_ROOT=root/'data'/('clean_'+category),
                               BEHAVIOR_DIR=root/'data/behavior_for_behavior', RESULTS_ROOT=root/'results', FIGURES_ROOT=root/'figures').items():
            setattr(cs, key, str(value))
        yield folder
    finally:
        sys.path[:] = old_path
        sys.argv[:] = old_argv
        os.chdir(str(old_cwd))
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
        for name in tuple(sys.modules):
            if name.startswith('_centered_w1_entry_'):
                sys.modules.pop(name, None)


def _entry_module(plan, folder, category, stage):
    _require_discrete(plan, category)
    name = '3.0.single_subject_sliding_all.py' if stage == 'subject' else '31.0.group_pattern_topomaps.py'
    module = _load_module(folder/name, '_centered_w1_entry_'+stage+'_'+category)
    root = Path(plan['root'])
    module.PROJECT_ROOT = root
    if stage == 'group':
        module.INPUT_ROOT = root/'results'/('decoding_idsess_'+category)
        module.GROUP_ROOT = root/'results'/('group_sliding_permutation_cluster_'+category)
        module.FIGURE_ROOT = root/'figures'/('decoding_pattern_topomaps_'+category)
        module.RESULT_ROOT = root/'results'/('decoding_pattern_topomaps_'+category)
    return module


def execute_entry(plan, work, task, stage):
    _require_discrete(plan, task['category'])
    options = _channel_options(plan)
    with category_context(plan, work, task['category']) as folder:
        module = _entry_module(plan, folder, task['category'], stage)
        args = [str(folder/('3.0.single_subject_sliding_all.py' if stage == 'subject' else '31.0.group_pattern_topomaps.py'))]
        if stage == 'subject':
            args += ['--subject', task['subject'], '--analysis', 'selected_patterns_only', '--n-jobs', '1']
        else:
            args += ['--channel-permutations', str(options['n_permutations']),
                     '--channel-alpha', str(options['alpha']), '--channel-seed', str(options['seed'])]
        args += ['--load-data', task['lock'], '--decode-type', 'w1', '--decode-method', 'sliding']
        sys.argv[:] = args
        print('ENTRY '+shlex.join(args), flush=True)
        return module.main()


def validate_subject_output(plan, work, task):
    _require_discrete(plan, task['category'])
    root, category = Path(plan['root']), task['category']
    core = task['subject']+'_'+task['lock']+'_w1_sliding'
    path = root/'results'/('decoding_idsess_'+category)/task['subject']/(core+'_patterns_'+category+'.npz')
    with np.load(path, allow_pickle=False) as saved:
        if (str(saved['pattern_schema'].item()) != SCHEMA or str(saved['pattern_transform'].item()) != TRANSFORM
                or str(saved['pattern_fit_scope'].item()) != FIT_SCOPE or not np.array_equal(saved['classes'], [0, 1])
                or saved['times'].shape != (len(task['times']),)
                or not np.allclose(saved['times'], task['times'], rtol=0, atol=1e-9)):
            raise RuntimeError('Missing or invalid new centered high-positive pattern output: '+str(path))
    with category_context(plan, work, category) as folder:
        reader = _entry_module(plan, folder, category, 'group')
        bundle = reader.load_subject_pattern(path, 'patterns')
        if bundle['subject'] != task['subject'] or bundle['pattern_metadata']['polarity'] != 'high_label_positive_low_label_negative':
            raise RuntimeError('Pattern output class/subject direction does not match its task')
    return dict(output=str(path), sha256=sha256(path), schema=SCHEMA)


def _selected_time_indices(times, tmin, tmax):
    """Mirror 31's 10 ms targets mapped to real fitted samples, without MNE."""
    interval = np.flatnonzero((times >= tmin - 1e-12) & (times <= tmax + 1e-12))
    if not len(interval):
        raise RuntimeError('Frozen significant interval contains no fitted samples')
    if len(interval) == 1:
        return interval
    available = times[interval]
    tolerance = max(float(np.median(np.diff(times))) * .51, 1e-9)
    step = SAMPLING_STEP_MS / 1000.
    selected = []
    for target in np.arange(available[0], available[-1] + step * .25, step):
        index = int(interval[np.argmin(np.abs(available - target))])
        if abs(float(times[index]) - target) <= tolerance and (not selected or index != selected[-1]):
            selected.append(index)
    return np.asarray(selected or [int(interval[0])], dtype=int)


def _saved_scalar(saved, key):
    value = np.asarray(saved[key])
    if value.shape != ():
        raise RuntimeError('Expected scalar output metadata: '+key)
    return value.item()


def _proof_array(saved, key, shape, boolean=False):
    value = np.asarray(saved[key])
    if value.shape != shape or (boolean and value.dtype.kind != 'b'):
        raise RuntimeError('Invalid sustained pattern output shape/type: '+key)
    if not boolean and not np.isfinite(value.astype(float)).all():
        raise RuntimeError('Non-finite sustained pattern output: '+key)
    return value if boolean else value.astype(float)


def _same_numbers(actual, expected, times=False):
    actual, expected = np.asarray(actual, float), np.asarray(expected, float)
    return (actual.shape == expected.shape and np.isfinite(actual).all()
            and np.allclose(actual, expected, rtol=0 if times else 1e-10,
                            atol=1e-12 if times else np.finfo(float).tiny))


def _validate_sustained_npz(saved, task, interval, options):
    required = {
        'pattern_schema', 'pattern_transform', 'pattern_fit_scope', 'polarity', 'cluster_source',
        'classes', 'category', 'visualization_schema', 'sampling_step_ms', 'channel_marker_semantics',
        'pattern_prefix', 'tmin', 'tmax', 'subjects', 'ch_names', 'selected_times', 'selected_times_ms',
        'subject_patterns', 'sign_multipliers', 'group_mean', 'group_sem', 'common_vmax',
        'channel_tested_times', 'channel_interval_mask', 'channel_mean_pattern',
        'channel_pointwise_pvalues', 'channel_pointwise_t_obs', 'channel_valid_cell_mask',
        'channel_sustained_positive', 'channel_sustained_negative', 'channel_h0_max_abs_t',
        'channel_alpha', 'channel_n_permutations_requested', 'channel_n_permutations_effective',
        'channel_seed', 'channel_correction_scope', 'channel_persistence_rule',
    }
    missing = required.difference(saved.files)
    if missing:
        raise RuntimeError('Missing sustained pattern proof fields: '+', '.join(sorted(missing)))
    expected_metadata = dict(pattern_schema=SCHEMA, pattern_transform=TRANSFORM,
        pattern_fit_scope=FIT_SCOPE, polarity='high_label_positive_low_label_negative',
        cluster_source='4.0_group_auc_cluster', category='discrete',
        visualization_schema=VISUALIZATION_SCHEMA, sampling_step_ms=SAMPLING_STEP_MS,
        channel_marker_semantics=CHANNEL_MARKER_SEMANTICS, pattern_prefix='patterns',
        channel_correction_scope=CHANNEL_CORRECTION_SCOPE, channel_persistence_rule=CHANNEL_PERSISTENCE_RULE,
        channel_alpha=options['alpha'], channel_n_permutations_requested=options['n_permutations'],
        channel_seed=options['seed'])
    if any(_saved_scalar(saved, key) != value for key, value in expected_metadata.items()):
        raise RuntimeError('Sustained high-positive pattern metadata/options differ from frozen plan')
    if (not np.array_equal(saved['classes'], [0, 1])
            or not _same_numbers([_saved_scalar(saved, 'tmin'), _saved_scalar(saved, 'tmax')],
                                 [interval['tmin'], interval['tmax']], times=True)):
        raise RuntimeError('Saved classes/interval differ from the frozen selection')
    subjects = np.asarray(saved['subjects']).astype(str)
    expected_subjects = sorted(task['subjects'])
    if (subjects.ndim != 1 or subjects.tolist() != expected_subjects or len(subjects) < 3
            or len(set(subjects)) != len(subjects)
            or any(re.fullmatch(r'sub\d+', subject) is None for subject in subjects)):
        raise RuntimeError('Saved group subjects differ from the frozen group')
    channels = np.asarray(saved['ch_names']).astype(str)
    if (channels.ndim != 1 or not len(channels) or len(set(channels)) != len(channels)
            or any(not name.strip() for name in channels)):
        raise RuntimeError('Invalid group channel names')
    times = np.asarray(task['times'], float)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise RuntimeError('Invalid frozen full fitted time axis')
    tested_times = _proof_array(saved, 'channel_tested_times', times.shape)
    if not _same_numbers(tested_times, times, times=True):
        raise RuntimeError('Channel tests must cover every frozen full fitted time sample')
    expected_interval = (times >= interval['tmin'] - 1e-12) & (times <= interval['tmax'] + 1e-12)
    interval_mask = _proof_array(saved, 'channel_interval_mask', times.shape, boolean=True)
    if not expected_interval.any() or not np.array_equal(interval_mask, expected_interval):
        raise RuntimeError('Persistence interval must contain exactly every real interval sample')
    selected_indices = _selected_time_indices(times, interval['tmin'], interval['tmax'])
    selected_times = _proof_array(saved, 'selected_times', (len(selected_indices),))
    if (not _same_numbers(selected_times, times[selected_indices], times=True)
            or not _same_numbers(_proof_array(saved, 'selected_times_ms', selected_times.shape),
                                 selected_times * 1000., times=True)):
        raise RuntimeError('Selected topomap times differ from the frozen 10 ms real-sample selection')
    full_shape = (len(channels), len(times))
    means = _proof_array(saved, 'channel_mean_pattern', full_shape)
    probabilities = _proof_array(saved, 'channel_pointwise_pvalues', full_shape)
    observed = _proof_array(saved, 'channel_pointwise_t_obs', full_shape)
    valid = _proof_array(saved, 'channel_valid_cell_mask', full_shape, boolean=True)
    positive = _proof_array(saved, 'channel_sustained_positive', (len(channels),), boolean=True)
    negative = _proof_array(saved, 'channel_sustained_negative', (len(channels),), boolean=True)
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise RuntimeError('Corrected channel p values must be finite probabilities')
    significant = valid[:, interval_mask] & (probabilities[:, interval_mask] < options['alpha'])
    expected_positive = np.all(significant & (means[:, interval_mask] > 0), axis=1)
    expected_negative = np.all(significant & (means[:, interval_mask] < 0), axis=1)
    if not np.array_equal(positive, expected_positive) or not np.array_equal(negative, expected_negative):
        raise RuntimeError('White/black markers do not satisfy corrected significance and sign at EVERY interval sample')
    selected_shape = (len(channels), len(selected_times))
    subject_patterns = _proof_array(saved, 'subject_patterns', (len(subjects),) + selected_shape)
    signs = _proof_array(saved, 'sign_multipliers', (len(subjects), len(selected_times)))
    group_mean = _proof_array(saved, 'group_mean', selected_shape)
    group_sem = _proof_array(saved, 'group_sem', selected_shape)
    vmax = _saved_scalar(saved, 'common_vmax')
    if (not np.all(signs == 1) or not _same_numbers(group_mean, subject_patterns.mean(axis=0))
            or not _same_numbers(group_mean, means[:, selected_indices])
            or not _same_numbers(group_sem, subject_patterns.std(axis=0, ddof=1) / np.sqrt(len(subjects)))
            or not np.isfinite(vmax) or vmax <= 0 or not _same_numbers(vmax, np.abs(group_mean).max())):
        raise RuntimeError('Selected subject/group patterns, full-time means, or unaligned signs are inconsistent')
    h0 = np.asarray(saved['channel_h0_max_abs_t'], float)
    effective = _saved_scalar(saved, 'channel_n_permutations_effective')
    if (h0.ndim != 1 or not np.isfinite(h0).all() or np.any(h0 < 0)
            or isinstance(effective, bool) or not isinstance(effective, int)
            or effective != len(h0) or not 0 <= effective <= options['n_permutations']
            or (valid.any() and not effective) or (not valid.any() and effective)):
        raise RuntimeError('Invalid saved channel permutation null distribution')
    if np.any(probabilities[~valid] != 1) or np.any(observed[~valid] != 0):
        raise RuntimeError('Degenerate channel/time cells must retain p=1 and t=0')
    if valid.any():
        # MNE tail=0 uses the empirical max-|t| survival probability. Search the
        # sorted saved null rather than allocating cells x permutations again.
        expected_p = (effective - np.searchsorted(np.sort(h0), np.abs(observed[valid]), side='left')) / float(effective)
        if not _same_numbers(probabilities[valid], expected_p):
            raise RuntimeError('Corrected p values differ from saved two-sided max-|t| evidence')
    return dict(channels=channels, times=times, interval=interval_mask, means=means,
                probabilities=probabilities, observed=observed, valid=valid,
                positive=positive, negative=negative, selected_times=selected_times)


def _csv_boolean(value):
    if str(value).lower() not in ('true', 'false'):
        raise RuntimeError('Statistics CSV contains a non-boolean flag')
    return str(value).lower() == 'true'


def _validate_statistics_csvs(channel_csv, time_csv, statistics):
    channels, times, mask = statistics['channels'], statistics['times'], statistics['interval']
    means, probabilities = statistics['means'], statistics['probabilities']
    rows = _rows(channel_csv)
    required = {'channel', 'sustained_positive', 'sustained_negative', 'marker', 'interval_start_s',
                'interval_end_s', 'n_interval_samples', 'min_mean_pattern', 'max_mean_pattern',
                'worst_corrected_p', 'valid_at_all_interval_samples'}
    if len(rows) != len(channels) or any(not required.issubset(row) for row in rows):
        raise RuntimeError('Incomplete sustained-channel CSV')
    for index, row in enumerate(rows):
        positive, negative = statistics['positive'][index], statistics['negative'][index]
        marker = 'white' if positive else ('black' if negative else '')
        if (row['channel'] != channels[index] or _csv_boolean(row['sustained_positive']) != positive
                or _csv_boolean(row['sustained_negative']) != negative or row['marker'] != marker
                or _integer(row['n_interval_samples'], 'interval samples') != int(mask.sum())
                or not _same_numbers([row['interval_start_s'], row['interval_end_s']],
                                     [times[mask][0], times[mask][-1]], times=True)
                or not _same_numbers([row['min_mean_pattern'], row['max_mean_pattern'], row['worst_corrected_p']],
                                     [means[index, mask].min(), means[index, mask].max(), probabilities[index, mask].max()])
                or _csv_boolean(row['valid_at_all_interval_samples']) != statistics['valid'][index, mask].all()):
            raise RuntimeError('Sustained-channel CSV differs from saved whole-interval statistics')
    rows = _rows(time_csv)
    required = {'channel', 'time_s', 'in_selected_interval', 'valid_test', 'mean_pattern', 't_obs', 'p_corrected'}
    if len(rows) != len(channels) * len(times) or any(not required.issubset(row) for row in rows):
        raise RuntimeError('Incomplete full channel-by-time statistics CSV')
    for flat_index, row in enumerate(rows):
        channel_index, time_index = divmod(flat_index, len(times))
        if (row['channel'] != channels[channel_index]
                or not _same_numbers(row['time_s'], times[time_index], times=True)
                or _csv_boolean(row['in_selected_interval']) != mask[time_index]
                or _csv_boolean(row['valid_test']) != statistics['valid'][channel_index, time_index]
                or not _same_numbers([row['mean_pattern'], row['t_obs'], row['p_corrected']],
                                     [means[channel_index, time_index], statistics['observed'][channel_index, time_index],
                                      probabilities[channel_index, time_index]])):
            raise RuntimeError('Channel-by-time CSV differs from saved full fitted-time statistics')


def _time_file_tag(time_s):
    ms = int(round(float(time_s) * 1000.))
    return ('-'+format(abs(ms), '04d') if ms < 0 else '+'+format(ms, '04d') if ms > 0 else '0000')+'ms'


def validate_group_output(plan, task):
    _require_discrete(plan, task['category'])
    options = _channel_options(plan)
    category, condition = task['category'], task['condition']
    root = Path(plan['root'])/'results'/('decoding_pattern_topomaps_'+category)/condition
    figures = Path(plan['root'])/'figures'/('decoding_pattern_topomaps_'+category)/condition
    report = root/('auto_cluster_selection_'+category+'.csv')
    hashes = {}
    def record(path):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError('Missing or empty sustained pattern product: '+str(path))
        hashes[str(path)] = sha256(path)
    record(report)
    rows = _rows(report)
    if not rows or any(row.get('condition') != condition for row in rows):
        raise RuntimeError('31 did not write a matching condition report')
    if not task['intervals']:
        if len(rows) != 1 or rows[0].get('status') != 'no_significant_clusters':
            raise RuntimeError('31 did not confirm the empty significant-cluster selection')
        return dict(status='skipped', report=str(report), reason='no_significant_clusters',
                    outputs=[dict(path=str(report), sha256=hashes[str(report)])])
    if len(rows) != len(task['intervals']) or any(row.get('status') != 'done' for row in rows):
        raise RuntimeError('31 reports unfinished or failed cluster maps')
    interval_proofs = []
    for interval, row in zip(task['intervals'], rows):
        required = {'cluster_index', 'tmin', 'tmax', 'cluster_p'}
        if (not required.issubset(row) or _integer(row['cluster_index'], 'reported cluster') != interval['cluster_index']
                or not _same_numbers([row['tmin'], row['tmax']], [interval['tmin'], interval['tmax']], times=True)
                or not _same_numbers(row['cluster_p'], interval['cluster_p'])):
            raise RuntimeError('31 cluster report differs from the frozen selection')
        stem = 'patterns_{:.3f}_{:.3f}s'.format(interval['tmin'], interval['tmax'])
        folder, figure_folder = root/stem, figures/stem
        path = folder/(stem+'_time_resolved_group_patterns_'+category+'.npz')
        record(path)
        with np.load(path, allow_pickle=False) as saved:
            statistics = _validate_sustained_npz(saved, task, interval, options)
        channel_csv = folder/(stem+'_sustained_channels_discrete.csv')
        time_csv = folder/(stem+'_channel_time_statistics_discrete.csv')
        record(channel_csv); record(time_csv)
        _validate_statistics_csvs(channel_csv, time_csv, statistics)
        frame_paths = [figure_folder/(stem+'_topo_'+_time_file_tag(time)+'_discrete.png')
                       for time in statistics['selected_times']]
        if (len(set(frame_paths)) != len(frame_paths)
                or set(figure_folder.glob(stem+'_topo_*_discrete.png')) != set(frame_paths)):
            raise RuntimeError('Expected exactly one PNG topomap per selected 10 ms sample; missing or stale frames')
        panel = figure_folder/(stem+'_time_resolved_panel_discrete.png')
        for product in frame_paths + [panel]:
            record(product)
        interval_proofs.append(dict(interval, n_interval_samples=int(statistics['interval'].sum()),
            selected_times=statistics['selected_times'].tolist(), n_topomap_pngs=len(frame_paths),
            white_channels=statistics['channels'][statistics['positive']].tolist(),
            black_channels=statistics['channels'][statistics['negative']].tolist()))
    if any(sha256(path) != expected for path, expected in hashes.items()):
        raise RuntimeError('Sustained pattern products changed during proof validation')
    return dict(status='done', report=str(report), visualization_schema=VISUALIZATION_SCHEMA,
                sampling_step_ms=SAMPLING_STEP_MS, channel_marker_semantics=CHANNEL_MARKER_SEMANTICS,
                channel_statistics=options, intervals=interval_proofs,
                outputs=[dict(path=path, sha256=value) for path, value in hashes.items()])


def worker(plan_path, stage, index):
    path = Path(plan_path).resolve()
    work, plan = path.parent, json.loads(path.read_text(encoding='utf-8'))
    _require_discrete(plan)
    _channel_options(plan)
    if stage not in ('subject', 'group') or index is None or index < 0:
        raise ValueError('Invalid centered pattern worker stage/index')
    marker = work/'markers'/stage/str(index)
    marker.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.done', '.skipped', '.failed', '.exitcode', '.proof.json'):
        marker.with_suffix(suffix).unlink(missing_ok=True)
    try:
        verify_unchanged(plan, work)
        task = plan['tasks'][stage][index]
        print('START {} {} {}'.format(stage, index, task), flush=True)
        result = execute_entry(plan, work, task, stage)
        if stage == 'subject':
            if not isinstance(result, dict):
                raise RuntimeError('Pattern-only fitting did not return a successful pattern result')
            proof = validate_subject_output(plan, work, task)
            state = 'done'
        else:
            if result != 0:
                raise RuntimeError('31 returned an unsuccessful result')
            proof = validate_group_output(plan, task)
            state = proof['status']
        verify_unchanged(plan, work)
        marker.with_suffix('.proof.json').write_text(json.dumps(proof, indent=2), encoding='utf-8')
        marker.with_suffix('.'+state).write_text(state.upper()+'\n', encoding='utf-8')
        marker.with_suffix('.exitcode').write_text('0\n', encoding='utf-8')
        print('{} {} {}'.format(state.upper(), stage, index), flush=True)
    except BaseException as error:
        marker.with_suffix('.failed').write_text(str(error)+'\n', encoding='utf-8')
        marker.with_suffix('.exitcode').write_text('1\n', encoding='utf-8')
        raise


@contextmanager
def submission_lock(root):
    path = Path(root)/'scripts/py/.centered_w1_patterns_submit.lock'
    try:
        path.mkdir()
    except FileExistsError:
        raise RuntimeError('Another centered-pattern submission is being prepared')
    try:
        yield
    finally:
        path.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--locks', nargs='+', choices=('s1', 'r1', 's2'), default=['s1', 'r1', 's2'])
    parser.add_argument('--categories', nargs='+', choices=('discrete',), default=['discrete'])
    parser.add_argument('--parallel', type=int, default=8)
    parser.add_argument('--channel-permutations', type=int, default=10000)
    parser.add_argument('--channel-alpha', type=float, default=.05)
    parser.add_argument('--channel-seed', type=int, default=12345)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--stage', choices=('subject', 'group'))
    parser.add_argument('--index', type=int)
    args = parser.parse_args()
    if args.worker is not None:
        return worker(args.worker, args.stage, args.index)
    if args.parallel < 1:
        parser.error('--parallel must be a positive integer')
    root = args.project_root.resolve()
    with submission_lock(root):
        if not args.dry_run:
            ensure_no_active_jobs()
        plan = make_plan(root, locks=args.locks, categories=args.categories, parallel=args.parallel,
                         channel_permutations=args.channel_permutations, channel_alpha=args.channel_alpha,
                         channel_seed=args.channel_seed)
        work = Path(tempfile.mkdtemp(prefix='centered_w1_patterns_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_',
                                    dir=str(root/'scripts/py')))
        snapshot(plan, work)
        write_workers(plan, work)
        (work/'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
        for row in plan['skips']:
            print('SKIP {category}/{lock}: {reason}'.format(**row), flush=True)
        print('Selected {} subject pattern fits and {} group tasks'.format(
            len(plan['tasks']['subject']), len(plan['tasks']['group'])), flush=True)
        print('Run directory: '+str(work), flush=True)
        if args.dry_run:
            print('DRY RUN: no Slurm queries or submissions; original AUC/group files unchanged')
            return
        verify_unchanged(plan, work)
        ensure_no_active_jobs()
        submit_plan(plan, work)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print('[ERROR] '+str(error), file=sys.stderr, flush=True)
        raise SystemExit(1)
