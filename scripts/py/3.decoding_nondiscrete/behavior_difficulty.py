"""Independent behavior-selected difficulty decoding; legacy definitions untouched."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile
from shutil import copy2

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from group_plot_style import save_sliding_figure, sliding_figure_path
from mne.stats import permutation_cluster_1samp_test
from sklearn.model_selection import StratifiedShuffleSplit

CATEGORY = 'nondiscrete'
FOLDER = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('BEHAVIOR_DIFFICULTY_PROJECT_ROOT', str(FOLDER.parents[2]))).resolve()
DEFAULT_RULE = ROOT/'results/behavior_defined_difficulty/definition.json'
SCHEMA = 'behavior-threshold-decoding-v1'


class UnestimablePair(ValueError):
    """A completed single-subject job has an audited single-class subset."""


def dependencies():
    """Keep category imports private when both copies are inspected in one process."""
    names = ('common_settings', 'eeg_baseline', 'utils')
    saved = {name: sys.modules.get(name) for name in names}
    modules = {}
    try:
        for name in names:
            unique = '_behavior_difficulty_'+CATEGORY+'_'+name
            spec = importlib.util.spec_from_file_location(unique, FOLDER/(name+'.py'))
            module = importlib.util.module_from_spec(spec)
            sys.modules[unique] = sys.modules[name] = module
            spec.loader.exec_module(module)
            modules[name] = module
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    cs = modules['common_settings']
    cs.PROJECT_ROOT = str(ROOT)
    cs.CLEAN_EEG_ROOT = str(ROOT/'data'/('clean_'+CATEGORY))
    cs.BEHAVIOR_DIR = str(ROOT/'data/behavior_for_behavior')
    return cs, modules['utils']


CS, utils = dependencies()


def read_rule(path):
    raw = Path(path).read_bytes()
    rule = json.loads(raw)
    if (rule.get('schema') != 'behavior-threshold-v1' or rule.get('status') != 'ready'
            or rule.get('alternative') != 'second>first' or rule.get('tasks') != 'pooled_trials'
            or rule.get('candidate_centers') != [.25, .75, 1.25, 1.75, 2.25, 2.75]
            or not 0 < rule.get('alpha', 0) < 1):
        raise ValueError('Wrong behavior difficulty definition')
    candidates = []
    for row in rule['test_results']:
        if row['difference'] <= 0:
            break
        if row['p_fdr'] < rule['alpha']:
            candidates.append(row)
    expected = min(candidates, key=lambda row: (row['difference'], row['center']))['center'] if candidates else None
    if rule.get('threshold_center') != expected or expected is None or not rule.get('reference_trials'):
        raise ValueError('Definition does not match its corrected behavior tests/reference')
    return rule, hashlib.sha256(raw).hexdigest()


def masks_for_behavior(behavior, rule, subject):
    """Always use the aligned Task1 reference, including in R1 and S2."""
    required = {'abs1', 'acc1', 'abs2', 'acc2', 'task', 'id_sess', '_epoch_trial_id', '_epoch_trial_key'}
    if not required.issubset(behavior.columns):
        raise ValueError('Missing aligned Task1 provenance: '+str(sorted(required-set(behavior.columns))))
    if subject not in rule['reference_trials']:
        raise ValueError('EEG subject is outside the behavior selection cohort: '+subject)
    values = pd.to_numeric(behavior.abs1, errors='raise').to_numpy(float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('abs1 must be finite and nonnegative')
    if behavior['_epoch_trial_key'].duplicated().any():
        raise ValueError('Duplicate aligned EEG trial keys')
    for pos, row in enumerate(behavior.to_dict('records')):
        reference = rule['reference_trials'][subject].get(str(row['id_sess']))
        index = float(row['_epoch_trial_id'])
        if reference is None or not np.isfinite(index) or index != int(index) or not 0 <= index < len(reference['abs1']):
            raise ValueError('Behavior definition and EEG session/trial identities differ')
        index = int(index)
        task = {'M-O': 'motion', 'O-M': 'orientation', 'motion': 'motion', 'orientation': 'orientation'}.get(str(row['task']))
        if (not np.isclose(values[pos], reference['abs1'][index], atol=1e-8, rtol=1e-7)
                or not np.isclose(float(row['abs2']), reference['abs2'][index], atol=1e-8, rtol=1e-7)
                or float(row['acc1']) != reference['acc1'][index]
                or float(row['acc2']) != reference['acc2'][index] or task != reference['task1'][index]):
            raise ValueError('Behavior calibration/accuracy/Task1 type differs from frozen definition')
    hard = values < rule['threshold_center']
    return hard, ~hard


def atomic_save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as handle:
        temporary = Path(handle.name)
        np.savez_compressed(handle, **payload)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def result_path(subject, lock, target, rule_hash):
    key = f'{subject}_{lock}_{target}_behavior_difficulty_{CATEGORY}.npz'
    return ROOT/'results'/('decoding_behavior_difficulty_'+CATEGORY)/rule_hash[:12]/subject/key


def run_subject(subject, lock, target, definition=DEFAULT_RULE, n_jobs=4, behavior_file=None, fit_file=None):
    rule, rule_hash = read_rule(definition)
    if lock not in ('s1', 'r1', 's2') or target not in ('acc1', 'acc2', 'w1') or n_jobs < 1:
        raise ValueError('Invalid lock, target or parallelism')
    request = utils.resolve_decoding_request(subject, lock, target, 'sliding')
    config = dict(rule_sha256=rule_hash, preprocessing=CS.PREPROCESSING_SCHEMA,
                  baseline=list(request['baseline']), crop=list(request['crop']), resample_hz=request['resample_hz'],
                  seed=CS.DEFAULT_RANDOM_STATE, test_size=CS.DEFAULT_TEST_SIZE, n_splits=CS.DEFAULT_N_SPLITS,
                  C=CS.DEFAULT_LOGREG_C, max_iter=CS.DEFAULT_MAX_ITER, solver='liblinear', penalty='l1',
                  class_weight='balanced', label=request['label_definition'], lock=lock, target=target,
                  source_sha256={name: hashlib.sha256((FOLDER/name).read_bytes()).hexdigest()
                                 for name in ('common_settings.py','utils.py','eeg_baseline.py','behavior_difficulty.py')},
                  versions={name: sys.modules[name].__version__ for name in ('numpy','mne','sklearn')})
    payload = dict(schema=SCHEMA, subject=subject, category=CATEGORY, lock=lock, target=target,
                   rule_sha256=rule_hash, config_json=json.dumps(config, sort_keys=True),
                   hard_status='pending', easy_status='pending')
    path = result_path(subject, lock, target, rule_hash)
    atomic_save(path, payload)
    try:
        data = utils.load_selected_subject(subject, request, behavior_path=behavior_file, fit_par_path=fit_file)
        behavior, epochs = data['beh_aligned'], data['epochs']
        y, label = utils.select_sliding_label(behavior, request, data['w1'])
        hard, easy = masks_for_behavior(behavior, rule, subject)
        X, times = epochs.get_data(), epochs.times.copy()
        payload.update(times=times, labels=y, abs1=pd.to_numeric(behavior.abs1).to_numpy(float),
                       hard_mask=hard, trial_keys=behavior['_epoch_trial_key'].to_numpy(dtype=str), label_definition=label)
        for subset, mask in [('hard', hard), ('easy', easy)]:
            indices = np.flatnonzero(mask)
            selected_y = y[mask]
            counts = np.bincount(selected_y.astype(int), minlength=2)
            payload[subset+'_n_trials'] = len(indices)
            payload[subset+'_class_counts'] = counts
            try:
                if len(counts) != 2 or counts.min() < 2:
                    raise ValueError('Need at least two trials in both label classes')
                cv = StratifiedShuffleSplit(n_splits=CS.DEFAULT_N_SPLITS, test_size=CS.DEFAULT_TEST_SIZE,
                                            random_state=CS.DEFAULT_RANDOM_STATE)
                splits = list(cv.split(indices, selected_y))
                if any(np.unique(selected_y[tr]).size != 2 or np.unique(selected_y[te]).size != 2 for tr, te in splits):
                    raise ValueError('A CV partition contains only one class')
            except ValueError as error:
                payload[subset+'_status'] = 'skipped'
                payload[subset+'_message'] = str(error)
                print('[SKIP]', subject, lock, target, subset, str(error))
                continue
            result = utils.run_sliding_decoding_core(X[mask], selected_y, times,
                random_state=CS.DEFAULT_RANDOM_STATE, test_size=CS.DEFAULT_TEST_SIZE,
                n_splits=CS.DEFAULT_N_SPLITS, n_jobs=n_jobs)
            payload.update({subset+'_scores': result['scores'], subset+'_mean': result['scores_mean'],
                            subset+'_train_indices': np.stack([indices[tr] for tr, _ in splits]),
                            subset+'_test_indices': np.stack([indices[te] for _, te in splits]),
                            subset+'_status': 'done'})
        atomic_save(path, payload)
    except BaseException as error:
        payload.update(hard_status='error', easy_status='error', error=repr(error))
        atomic_save(path, payload)
        raise
    print('[SAVE]', path)
    return path


def cluster(values, tail, n_permutations):
    probability = 1-.05/(2 if tail == 0 else 1)
    threshold = student_t.ppf(probability, len(values)-1)
    stat, clusters, p, null = permutation_cluster_1samp_test(values, threshold=threshold,
        tail=tail, n_permutations=n_permutations, seed=12345, out_type='mask', n_jobs=1, verbose=False)
    masks = np.zeros((len(clusters), values.shape[1]), dtype=bool)
    for index, indices in enumerate(clusters):
        masks[index][indices] = True
    significant = masks[p < .05].any(axis=0) if len(p) else np.zeros(values.shape[1], bool)
    return dict(t_obs=stat, cluster_masks=masks, p_values=p, null=null, significant=significant)


def run_group(lock, target, definition=DEFAULT_RULE, n_permutations=5000, cohort=None):
    rule, rule_hash = read_rule(definition)
    key = f'{lock}_{target}_behavior_difficulty'
    out = ROOT/'results'/('group_behavior_difficulty_'+CATEGORY)/rule_hash[:12]/key
    figdir = ROOT/'figures'/('group_behavior_difficulty_'+CATEGORY)/rule_hash[:12]/key
    out.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)
    # An old success marker/figure must not survive a failed refresh.
    products = [out/'group.npz', sliding_figure_path(figdir/(key+'.png'), identity='rule_'+rule_hash), sliding_figure_path(figdir/(key+'.pdf'), identity='rule_'+rule_hash)]
    for path in products:
        path.unlink(missing_ok=True)
    state_path = out/'status.json'
    state_path.write_text(json.dumps(dict(status='pending')), encoding='utf-8')
    rows, subjects, hard, easy, times, config = [], [], [], [], None, None
    input_hashes, bad_inputs = {}, []
    try:
        inputs = ROOT/'results'/('decoding_behavior_difficulty_'+CATEGORY)/rule_hash[:12]
        candidates = sorted({p.name for p in (ROOT/'data'/('clean_'+CATEGORY)).glob('sub*') if p.is_dir()})
        candidates = sorted(set(candidates) | {p.name for p in inputs.glob('sub*') if p.is_dir()})
        if cohort is not None:
            declared = json.loads(Path(cohort).read_text(encoding='utf-8'))
            if declared.get('rule_sha256') != rule_hash or declared.get('category') != CATEGORY:
                raise ValueError('Wrong cohort manifest category or definition')
            candidates = declared['subjects']
            if not candidates or len(set(candidates)) != len(candidates):
                raise ValueError('Empty/duplicate requested cohort')
        for subject in candidates:
            path = result_path(subject, lock, target, rule_hash)
            try:
                input_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                with np.load(path, allow_pickle=False) as data:
                    if subject not in rule['reference_trials']:
                        raise ValueError('Subject outside behavior selection cohort')
                    for name, expected in [('schema', SCHEMA), ('subject', subject), ('category', CATEGORY),
                                           ('lock', lock), ('target', target), ('rule_sha256', rule_hash)]:
                        if data[name].item() != expected:
                            raise ValueError('Wrong '+name)
                    statuses = [data[s+'_status'].item() for s in ('hard','easy')]
                    if any(status not in ('done','skipped') for status in statuses):
                        raise ValueError('Single subject job pending, failed, or interrupted')
                    if 'skipped' in statuses:
                        raise UnestimablePair('Both difficulty subsets must be estimable; '
                                         +str({s: str(data[s+'_status'].item())+': '+str(data.get(s+'_message',''))
                                               for s in ('hard', 'easy')}))
                    t, a, b = data['times'], data['hard_mean'], data['easy_mean']
                    this_config = data['config_json'].item()
                    this_settings = json.loads(this_config)
                    if (this_settings['rule_sha256'] != rule_hash or this_settings.get('lock') != lock
                            or this_settings.get('target') != target):
                        raise ValueError('Wrong configuration definition')
                    for subset, curve in [('hard', a), ('easy', b)]:
                        raw = data[subset+'_scores']
                        if (raw.shape != (this_settings['n_splits'], len(t)) or not np.isfinite(raw).all()
                                or np.any((raw < 0) | (raw > 1)) or not np.allclose(raw.mean(axis=0), curve, rtol=0, atol=1e-12)):
                            raise ValueError('Stored curve does not match fold ROC AUC')
                    if t.ndim != 1 or len(t) < 2 or np.any(np.diff(t) <= 0) or not np.isfinite(t).all():
                        raise ValueError('Invalid time axis')
                    dt = 1/this_settings['resample_hz']
                    crop = this_settings['crop']
                    if (not np.allclose(np.diff(t), dt, rtol=0, atol=1e-8)
                            or abs(t[0]-crop[0]) > dt/2+1e-8
                            or not crop[1]-dt-1e-8 <= t[-1] <= crop[1]+1e-8):
                        raise ValueError('Time grid does not cover the declared crop')
                    if any(v.shape != t.shape or not np.isfinite(v).all() or np.any((v < 0) | (v > 1)) for v in (a, b)):
                        raise ValueError('Invalid ROC AUC curves')
                    if times is not None and (not np.array_equal(times, t) or config != this_config):
                        raise ValueError('Mixed preprocessing/model/rule or time axis')
                    times, config = t.copy(), this_config
                    input_hashes[str(path)] = input_hash
                    hard.append(a.copy()); easy.append(b.copy()); subjects.append(subject)
                    rows.append(dict(subject=subject, status='included', hard_n=int(data['hard_n_trials']),
                                     easy_n=int(data['easy_n_trials']), file=str(path), reason=''))
            except Exception as error:
                if not isinstance(error, UnestimablePair):
                    bad_inputs.append(subject)
                rows.append(dict(subject=subject, status='excluded', file=str(path), reason=str(error)))
        pd.DataFrame(rows, columns=['subject', 'status', 'hard_n', 'easy_n', 'file', 'reason']).to_csv(out/'subjects.csv', index=False)
        if target == 'w1':
            state = dict(status='not_estimable', n_paired=0,
                reason='Both w1 and difficulty are single thresholds of abs1: at least one subset is necessarily single-class for every subject.')
            state_path.write_text(json.dumps(state), encoding='utf-8')
            print('[NOT_ESTIMABLE]', CATEGORY, key, state['reason'])
            return state
        if cohort is not None and bad_inputs:
            raise ValueError('Frozen cohort has missing, failed or incompatible subject jobs: '+str(bad_inputs))
        if len(subjects) < 3:
            raise ValueError('Need at least 3 matched subjects with both subsets; see subjects.csv')
        hard, easy = np.stack(hard), np.stack(easy)
        values = dict(hard=hard-.5, easy=easy-.5, difference=hard-easy)
        statistics = {name: cluster(v, 0 if name == 'difference' else 1, n_permutations) for name, v in values.items()}
        payload = dict(schema=SCHEMA, subjects=np.asarray(subjects), times=times, hard=hard, easy=easy,
                       rule_sha256=rule_hash, config_json=config, n_permutations=n_permutations,
                       statistical_unit='paired subject means', correction_scope='time within each of 3 tests',
                       inference='exploratory; subsets may have unequal trial counts',
                       sources_json=json.dumps(input_hashes, sort_keys=True))
        records = []
        for name, stats in statistics.items():
            payload.update({name+'_'+k: v for k, v in stats.items()})
            for index, (mask, pvalue) in enumerate(zip(stats['cluster_masks'], stats['p_values'])):
                selected = np.flatnonzero(mask)
                records.append(dict(comparison=name, cluster=index, p=float(pvalue),
                                    start=float(times[selected[0]]), end=float(times[selected[-1]])))
        pd.DataFrame(records, columns=['comparison','cluster','p','start','end']).to_csv(out/'clusters.csv', index=False)
        fig, ax = plt.subplots(figsize=(10, 5.5))
        for name, array, color, style in [('hard', hard, '#1f77b4', '-'), ('easy', easy, '#e68100', '--')]:
            mean, sem = array.mean(axis=0), array.std(axis=0, ddof=1)/np.sqrt(len(array))
            ax.plot(times, mean, color=color, linestyle=style, label=name, linewidth=2)
            ax.fill_between(times, mean-sem, mean+sem, color=color, alpha=.18)
        ax.axhline(.5, color='gray', linestyle=':')
        ax.axvline(0, color='gray', linestyle=':')
        for name, y, color, label in [('hard', 1.025, 'gold', 'hard > chance'),
                                    ('easy', 1.075, 'red', 'easy > chance'),
                                    ('difference', 1.125, 'black', 'hard vs easy (paired)')]:
            mask = statistics[name]['significant']
            segments = np.split(np.flatnonzero(mask), np.flatnonzero(np.diff(np.flatnonzero(mask)) > 1)+1)
            for i, indices in enumerate(segment for segment in segments if len(segment)):
                half = np.median(np.diff(times))/2
                ax.plot([times[indices[0]]-half, times[indices[-1]]+half], [y,y],
                        transform=ax.get_xaxis_transform(), color=color, linewidth=4, clip_on=False,
                        label=label if i == 0 else '_nolegend_')
        lower = min((v.mean(axis=0)-v.std(axis=0, ddof=1)/np.sqrt(len(v))).min() for v in (hard,easy))
        upper = max((v.mean(axis=0)+v.std(axis=0, ddof=1)/np.sqrt(len(v))).max() for v in (hard,easy))
        ax.set_ylim(min(.45, lower-.01), max(.65, upper+.01))
        ax.set_title(f'{CATEGORY} | {lock} | {target} | hard vs easy', pad=58)
        from group_plot_style import style_sliding_axis
        style_sliding_axis(ax, times, lock, metric='ROC AUC')
        fig.text(.5,.018,'Paired subject means +/- SEM; behavior-selected exploratory groups.\n'
                 'Cluster membership corrected over time within each test; trial counts can differ.', ha='center', fontsize=8)
        fig.tight_layout(rect=(0,.12,1,1))
        try:
            for suffix in ('png','pdf'):
                save_sliding_figure(fig, figdir/(key+'.'+suffix), identity='rule_'+rule_hash, dpi=180, bbox_inches='tight')
        finally:
            plt.close(fig)
        if any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest for path, digest in input_hashes.items()):
            raise ValueError('Subject input changed during group computation')
        atomic_save(out/'group.npz', payload)
        state_path.write_text(json.dumps(dict(status='done', n_paired=len(subjects))), encoding='utf-8')
        print('[DONE]', CATEGORY, key, 'paired subjects', len(subjects))
        return dict(status='done', n_paired=len(subjects))
    except BaseException as error:
        for path in products:
            path.unlink(missing_ok=True)
        state_path.write_text(json.dumps(dict(status='error', reason=repr(error))), encoding='utf-8')
        raise


def single_cli(default_subject='sub18', default_lock='s1', default_target='w1', default_rule=DEFAULT_RULE, default_jobs=4):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--subject', default=default_subject)
    p.add_argument('--load-data', choices=['s1','r1','s2'], default=default_lock)
    p.add_argument('--decode-type', choices=['acc1','acc2','w1'], default=default_target)
    p.add_argument('--definition', type=Path, default=default_rule)
    p.add_argument('--n-jobs', type=int, default=default_jobs)
    p.add_argument('--behavior-file', type=Path)
    p.add_argument('--fit-file', type=Path)
    a = p.parse_args()
    return run_subject(a.subject, a.load_data, a.decode_type, a.definition, a.n_jobs, a.behavior_file, a.fit_file)


def group_cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--load-data', nargs='+', choices=['s1','r1','s2'], default=['s1','r1','s2'])
    p.add_argument('--decode-type', nargs='+', choices=['acc1','acc2','w1'], default=['acc1','acc2','w1'])
    p.add_argument('--definition', type=Path, default=DEFAULT_RULE)
    p.add_argument('--n-permutations', type=int, default=5000)
    p.add_argument('--cohort', type=Path, help='Frozen manifest.json from the generator')
    a = p.parse_args()
    if a.n_permutations < 2:
        p.error('Need at least 2 permutations')
    failures, summaries = [], []
    for lock in a.load_data:
        for target in a.decode_type:
            try:
                state = run_group(lock, target, a.definition, a.n_permutations, a.cohort)
                summaries.append(dict(lock=lock, target=target, **state))
            except Exception as error:
                failures.append(dict(lock=lock, target=target, error=repr(error)))
                summaries.append(dict(lock=lock, target=target, status='error', reason=repr(error)))
                print('[ERROR]', lock, target, repr(error))
    out = ROOT/'results'/('group_behavior_difficulty_'+CATEGORY)/read_rule(a.definition)[1][:12]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(out/'summary.csv', index=False)
    if failures:
        raise RuntimeError(f'{len(failures)} failed conditions; see each status.json and subjects.csv')


def generate_jobs(subjects='auto', locks=('s1','r1','s2'), targets=('acc1','acc2','w1'),
                  definition=DEFAULT_RULE, n_jobs=4, run_tag='behavior1', max_concurrent=4, job_dir=None):
    rule, _ = read_rule(definition)
    if not re.fullmatch(r'[A-Za-z0-9_-]+', run_tag) or n_jobs < 1 or max_concurrent < 1:
        raise ValueError('Invalid server settings')
    clean = ROOT/'data'/('clean_'+CATEGORY)
    names = (sorted(p.name for p in clean.glob('sub*') if p.is_dir() and re.fullmatch(r'sub\d+',p.name)
                    and any(p.glob('clean_epochs_*_ICA_*.fif'))) if subjects == 'auto'
             else ([subjects] if isinstance(subjects,str) else list(subjects)))
    if not names or len(set(names)) != len(names) or any(not re.fullmatch(r'sub\d+',s) for s in names):
        raise ValueError('Need nonempty distinct subXX subjects with clean EEG')
    unknown = set(names) - set(rule['reference_trials'])
    if unknown:
        raise ValueError('EEG subjects absent from behavior selection cohort: '+str(sorted(unknown)))
    if any(not any((clean/subject).glob('clean_epochs_*_ICA_*.fif')) for subject in names):
        raise ValueError('Some requested subjects lack clean EEG files')
    if not locks or not targets or not set(locks) <= {'s1','r1','s2'} or not set(targets) <= {'acc1','acc2','w1'}:
        raise ValueError('Invalid conditions')
    out = Path(job_dir) if job_dir is not None else FOLDER.parent/f'bash_behavior_difficulty_{run_tag}_{CATEGORY}'
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Choose a new run_tag/job directory: '+str(out))
    out.mkdir(parents=True, exist_ok=True)
    (out/'outputs').mkdir(exist_ok=True)
    for name in ('behavior_difficulty.py','common_settings.py','utils.py','eeg_baseline.py','group_plot_style.py',
                 '47.0.group_behavior_defined_difficulty_cluster.py'):
        copy2(FOLDER/name, out/name)
    copy2(definition, out/'definition.json')
    tasks = []
    for subject in names:
        for lock in locks:
            for target in targets:
                key = f'{subject}_{lock}_{target}'
                py = out/f'decode_{key}.py'
                py.write_text('from pathlib import Path\nimport os\nos.environ["BEHAVIOR_DIFFICULTY_PROJECT_ROOT"] = '+repr(str(ROOT))+'\nfrom behavior_difficulty import single_cli\n'
                    +f"if __name__ == '__main__':\n    single_cli({subject!r}, {lock!r}, {target!r}, Path(__file__).with_name('definition.json'), {n_jobs})\n", encoding='utf-8')
                shell = out/f'proc_{key}.sh'
                shell.write_text('#!/bin/bash -l\n#SBATCH --job-name=BD-'+key+'\n#SBATCH --account=ChenQi_13\n'
                    +f'#SBATCH --nodes=1\n#SBATCH --ntasks=1\n#SBATCH --cpus-per-task={n_jobs}\n#SBATCH --mem=16G\n#SBATCH --time=100:00:00\n'
                    +f'#SBATCH --output={out.resolve().as_posix()}/outputs/{key}_%j.out\n#SBATCH --error={out.resolve().as_posix()}/outputs/{key}_%j.err\n'
                    +'set -euo pipefail\nsource /home/ChenQi_13/miniconda3/etc/profile.d/conda.sh\n'
                    +'conda activate /home/ChenQi_13/miniconda3/envs/decoding_env\n'
                    +'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n'
                    +'cd '+shlex.quote(out.resolve().as_posix())+'\n'
                    +'/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python -u '+shlex.quote(py.name)+'\n', encoding='utf-8')
                tasks.append(shell.resolve().as_posix())
    (out/'tasks.txt').write_text('\n'.join(tasks)+'\n', encoding='utf-8')
    (out/'manifest.json').write_text(json.dumps(dict(subjects=names, category=CATEGORY,
        rule_sha256=read_rule(definition)[1], locks=list(locks), targets=list(targets), n_jobs=n_jobs), indent=2), encoding='utf-8')
    array = '#!/bin/bash -l\n#SBATCH --job-name=BD-array-'+CATEGORY+'\n#SBATCH --account=ChenQi_13\n'
    array += f'#SBATCH --array=0-{len(tasks)-1}%{max_concurrent}\n#SBATCH --nodes=1\n#SBATCH --ntasks=1\n#SBATCH --cpus-per-task={n_jobs}\n#SBATCH --mem=16G\n#SBATCH --time=100:00:00\n'
    array += f'#SBATCH --output={out.resolve().as_posix()}/outputs/array_%A_%a.out\n#SBATCH --error={out.resolve().as_posix()}/outputs/array_%A_%a.err\n'
    array += 'set -euo pipefail\nfile=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" '+shlex.quote(str((out/'tasks.txt').resolve()).replace('\\','/'))+')\n[[ -f "$file" ]]\nbash "$file"\n'
    (out/'submit_array.sh').write_text(array, encoding='utf-8')
    group_shell = '#!/bin/bash -l\n#SBATCH --job-name=BD-group-'+CATEGORY+'\n#SBATCH --account=ChenQi_13\n'
    group_shell += '#SBATCH --nodes=1\n#SBATCH --ntasks=1\n#SBATCH --cpus-per-task=1\n#SBATCH --mem=16G\n#SBATCH --time=100:00:00\n'
    group_shell += f'#SBATCH --output={out.resolve().as_posix()}/outputs/group_%j.out\n#SBATCH --error={out.resolve().as_posix()}/outputs/group_%j.err\n'
    group_shell += 'set -euo pipefail\nsource /home/ChenQi_13/miniconda3/etc/profile.d/conda.sh\nconda activate /home/ChenQi_13/miniconda3/envs/decoding_env\nexport OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n'
    group_shell += 'cd '+shlex.quote(out.resolve().as_posix())+'\nexport BEHAVIOR_DIFFICULTY_PROJECT_ROOT='+shlex.quote(str(ROOT))+'\n/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python -u 47.0.group_behavior_defined_difficulty_cluster.py --definition definition.json --cohort manifest.json --load-data '+' '.join(locks)+' --decode-type '+' '.join(targets)+'\n'
    (out/'group.sh').write_text(group_shell, encoding='utf-8')
    submit = '#!/bin/bash\nset -euo pipefail\ncd '+shlex.quote(out.resolve().as_posix())+'\n'
    submit += 'jid=$(sbatch --parsable submit_array.sh)\njid=${jid%%;*}\nprintf "Single array: %s\\n" "$jid"\nsbatch --dependency="afterok:$jid" group.sh\n'
    (out/'submit_all.sh').write_text(submit, encoding='utf-8')
    print('[GENERATED]', len(tasks), 'Python/shell pairs:', out)
    print('bash', out/'submit_all.sh')
    return out
