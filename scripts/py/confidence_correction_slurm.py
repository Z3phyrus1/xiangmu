"""Prepare, explicitly clean, and submit the confidence-label correction jobs.

Only this operational helper creates Slurm files; decoding entrypoints and
scientific settings are unchanged. No Slurm accounting service is required.
"""
import argparse
import ast
from datetime import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

CATEGORIES = ('discrete',)
SCRIPTS = {
    'sliding': '11.0.single_subject_sliding_confidence_conditioned.py',
    'generalization': '13.0.single_subject_generalization_confidence_conditioned.py',
    'patterns': '3.0.single_subject_sliding_all.py',
    'group_sliding': '12.0.group_sliding_confidence_conditioned_paired_ttest.py',
    'group_generalization': '14.0.group_generalization_confidence_conditioned_cluster.py',
    'group_auc': '4.0.group_sliding_all_cluster.py',
    'group_topomaps': '31.0.group_pattern_topomaps.py',
    'group_joint': '12.1.group_sliding_confidence_conditioned_category_comparison.py',
    'window': '37.0.plot_channel_pattern_and_importance.py',
}
WINDOW = 's1_to_s2_w1_permutation_importance'


def _json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def _subjects(folder):
    return sorted([p.name for p in folder.iterdir() if p.is_dir() and re.fullmatch(r'sub\d+', p.name)],
                  key=lambda name: int(name[3:])) if folder.is_dir() else []


def _code_hashes(root, categories=CATEGORIES):
    files = [root/'scripts/py'/Path(__file__).name]
    for category in categories:
        folder = root/'scripts/py'/('3.decoding_'+category)
        for name in SCRIPTS.values():
            if not (folder/name).is_file():
                raise FileNotFoundError(folder/name)
        tree = ast.parse((folder/'common_settings.py').read_text(encoding='utf-8-sig'))
        definition = next((node.value.value for node in tree.body if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant) and any(isinstance(t, ast.Name)
                and t.id == 'CONFIDENCE_LABEL_DEFINITION' for t in node.targets)), None)
        if definition != 'abs1 >= sub2.w1':
            raise ValueError('Sync the high>=w1 sources first: '+str(folder))
        files += sorted(folder.glob('*.py'))
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def _tasks(plan):
    single, groups, channels = [], [], []
    for category in plan['cohorts']:
        for subject in plan['cohorts'][category]:
            for kind in ('sliding', 'generalization'):
                single.append(dict(category=category, subject=subject, kind=kind))
            for lock in ('s1', 'r1', 's2'):
                single.append(dict(category=category, subject=subject, kind='patterns', lock=lock))
            if plan['window_enabled'][category]:
                single.append(dict(category=category, subject=subject, kind='window'))
        for kind in ('group_sliding', 'group_generalization', 'group_patterns'):
            groups.append(dict(category=category, kind=kind))
        if plan['window_enabled'][category]:
            groups.append(dict(category=category, kind='group_window'))
        for lock in plan['channel_locks'][category]:
            channels.append(dict(category=category, kind='channel', lock=lock))
    if len(plan['cohorts']) > 1:
        groups.append(dict(category='discrete', kind='group_joint'))
    return single, groups, channels


def _cleanup_targets(plan):
    targets = set()
    for category in plan['cohorts']:
        for tree in ('results', 'figures'):
            for name in ('confidence_conditioned_auc_'+category,
                         'group_confidence_conditioned_auc_ttest_'+category):
                targets.add(f'{tree}/{name}')
            targets.add(f'{tree}/group_cross_task_generalization_{category}/confidence_conditioned')
            for subject in plan['result_subjects'][category]:
                targets.add(f'{tree}/cross_task_generalization_{category}/{subject}/confidence_conditioned')
            for lock in ('s1', 'r1', 's2'):
                targets.add(f'{tree}/decoding_pattern_topomaps_{category}/{lock}_w1_sliding')
            if plan['window_enabled'][category]:
                targets.add(f'{tree}/group_cross_task_generalization_{category}/standard/{WINDOW}')
            for lock in plan['channel_locks'][category]:
                targets.add(f'{tree}/decoding_channel_attribution_{category}/{lock}_w1_sliding')
        for subject in plan['result_subjects'][category]:
            for lock in ('s1', 'r1', 's2'):
                targets.add(f'results/decoding_idsess_{category}/{subject}/{subject}_{lock}_w1_sliding_patterns_{category}.npz')
            if plan['window_enabled'][category]:
                targets.add(f'results/cross_task_generalization_{category}/{subject}/standard/{subject}_{WINDOW}_{category}.npz')
    for tree in ('results', 'figures'):
        targets.add(f'{tree}/group_sliding_category_comparison/confidence')
    return sorted(targets)


def commands(plan, task):
    root = Path(plan['root'])
    category, kind = task['category'], task['kind']
    folder = root/'scripts/py'/('3.decoding_'+category)
    def command(name, *args):
        return [plan['python'], '-u', str(folder/SCRIPTS[name]), *args]
    subject_args = ['--subject', task['subject'], '--n-jobs', '1'] if 'subject' in task else []
    if kind == 'sliding':
        return [command('sliding', *subject_args)]
    if kind == 'generalization':
        return [command('generalization', *subject_args, '--overwrite')]
    if kind == 'patterns':
        return [command('patterns', *subject_args, '--load-data', task['lock'], '--decode-type', 'w1',
                        '--decode-method', 'sliding', '--analysis', 'selected_patterns_only')]
    if kind == 'window':
        return [command('window', '--stage', 'subject', *subject_args, '--overwrite')]
    if kind in ('group_sliding', 'group_generalization', 'group_joint'):
        return [command(kind)]
    if kind == 'group_patterns':
        return [command('group_auc', '--load-data', 's1', 'r1', 's2', '--decode-type', 'w1')] + [
            command('group_topomaps', '--load-data', lock, '--decode-type', 'w1', '--decode-method', 'sliding')
            for lock in ('s1', 'r1', 's2')]
    if kind == 'group_window':
        return [command('window', '--stage', 'group', '--subjects', *plan['cohorts'][category],
                        '--n-jobs', '1', '--overwrite')]
    if kind == 'channel':
        return [command('group_topomaps', '--channel-analysis', '--stage', 'all',
                        '--load-data', task['lock'], '--decode-type', 'w1')]
    raise ValueError('Unknown correction task: '+kind)


def _shell(python, driver):
    return f'''#!/bin/bash -l
#SBATCH --account=ChenQi_13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=100:00:00
set -euo pipefail
source /home/ChenQi_13/miniconda3/etc/profile.d/conda.sh
conda activate /home/ChenQi_13/miniconda3/envs/decoding_env
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec {shlex.quote(str(python))} -u {shlex.quote(str(driver))} run "$1" "$2" "$SLURM_ARRAY_TASK_ID"
'''


def prepare(root, python, parallel=4):
    root, python = Path(root).resolve(), Path(python).resolve()
    if not python.is_file() or not isinstance(parallel, int) or parallel < 1:
        raise ValueError('Need an existing Python interpreter and positive parallel limit')
    plan = dict(schema='confidence-correction-slurm-v1', root=str(root), python=str(python),
                parallel=parallel, cohorts={}, result_subjects={}, window_enabled={}, channel_locks={})
    plan['code_hashes'] = _code_hashes(root)
    for category in CATEGORIES:
        cohort = _subjects(root/'data'/('clean_'+category))
        if not cohort:
            raise ValueError('No clean subjects: '+category)
        score_root = root/'results'/('decoding_idsess_'+category)
        orphan_scores = [subject for subject in _subjects(score_root) if subject not in cohort and any(
            (score_root/subject/f'{subject}_{lock}_w1_sliding_scores_{category}.npz').is_file()
            for lock in ('s1', 'r1', 's2'))]
        if orphan_scores:
            raise ValueError('Historical w1 AUC subjects lack clean data in '+category+': '+
                             ','.join(orphan_scores)+'; restore their clean data before preparing 4->31')
        plan['cohorts'][category] = cohort
        names = set(cohort)
        for parent in ('results/decoding_idsess_', 'results/cross_task_generalization_',
                       'figures/cross_task_generalization_'):
            names.update(_subjects(root/(parent+category)))
        plan['result_subjects'][category] = sorted(names, key=lambda name: int(name[3:]))
        cache = root/'results'/('cross_task_generalization_'+category)
        group = Path('group_cross_task_generalization_'+category)/'standard'/WINDOW
        plan['window_enabled'][category] = any(
            (cache/subject/'standard'/f'{subject}_{WINDOW}_{category}.npz').is_file() for subject in names
        ) or any((root/tree/group).is_dir() for tree in ('results', 'figures'))
        plan['channel_locks'][category] = [lock for lock in ('s1', 'r1', 's2') if any(
            (root/tree/('decoding_channel_attribution_'+category)/(lock+'_w1_sliding')).is_dir()
            for tree in ('results', 'figures'))]
    plan['single_tasks'], plan['group_tasks'], plan['channel_tasks'] = _tasks(plan)
    plan['cleanup_paths'] = _cleanup_targets(plan)
    base = root/'scripts/py'
    run = Path(tempfile.mkdtemp(prefix='confidence_correction_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_', dir=base))
    (run/'logs').mkdir()
    _json(run/'plan.json', plan)
    (run/'run_tasks.sh').write_bytes(_shell(python, base/Path(__file__).name).encode('utf-8'))
    (run/'cleanup_paths.txt').write_text('\n'.join(str(root/p) for p in plan['cleanup_paths'])+'\n', encoding='utf-8')
    with (run/'task_index.tsv').open('w', encoding='utf-8', newline='\n') as output:
        output.write('stage\tindex\tcategory\tkind\tsubject\tlock\tcommands\n')
        for stage in ('single', 'group', 'channel'):
            for index, task in enumerate(plan[stage+'_tasks']):
                output.write('\t'.join([stage, str(index), task['category'], task['kind'],
                    task.get('subject', ''), task.get('lock', ''),
                    ' && '.join(shlex.join(c) for c in commands(plan, task))])+'\n')
    (base/'latest_confidence_correction_run.txt').write_text(str(run)+'\n', encoding='utf-8')
    print('Prepared %d subject tasks, %d group tasks, %d channel tasks: %s' % (
        len(plan['single_tasks']), len(plan['group_tasks']), len(plan['channel_tasks']), run), file=sys.stderr)
    for category in CATEGORIES:
        print('%s: n=%d; rebuild existing workflow37=%s' % (
            category, len(plan['cohorts'][category]), plan['window_enabled'][category]), file=sys.stderr)
        print('%s: existing channel-analysis locks=%s' % (category, plan['channel_locks'][category]), file=sys.stderr)
    return run


def _load(run):
    run = Path(run).resolve()
    plan = json.loads((run/'plan.json').read_text(encoding='utf-8'))
    root = Path(plan['root']).resolve()
    if plan['schema'] != 'confidence-correction-slurm-v1' or run.parent != root/'scripts/py' or not run.name.startswith('confidence_correction_'):
        raise ValueError('Invalid correction run directory/schema')
    for field in ('cohorts', 'result_subjects'):
        if (not plan[field] or not set(plan[field]).issubset({'discrete', 'nondiscrete'})
                or set(plan[field]) != set(plan['cohorts'])):
            raise ValueError('Invalid category inventory')
        for names in plan[field].values():
            if not names or len(names) != len(set(names)) or any(not re.fullmatch(r'sub\d+', s) for s in names):
                raise ValueError('Invalid frozen subject inventory')
    for category in plan['cohorts']:
        if _subjects(root/'data'/('clean_'+category)) != plan['cohorts'][category]:
            raise ValueError('Clean cohort changed after preparation: '+category+'; prepare a new run')
    if plan['cleanup_paths'] != _cleanup_targets(plan):
        raise ValueError('Modified cleanup allowlist; prepare a new run')
    if (plan['single_tasks'], plan['group_tasks'], plan['channel_tasks']) != _tasks(plan):
        raise ValueError('Modified frozen task inventory')
    if _code_hashes(root, tuple(plan['cohorts'])) != plan['code_hashes']:
        raise ValueError('Sources changed after preparation; prepare a new run and do not mix code versions')
    return run, plan


def clean_old(run):
    run, plan = _load(run)
    if (run/'submission.json').exists():
        raise ValueError('Already submitted: do not delete outputs of this run')
    root = Path(plan['root'])
    paths = []
    # Validate EVERY resolved path before deleting any target.
    for relative in plan['cleanup_paths']:
        parts = PurePosixPath(relative).parts
        path = root/relative
        if not parts or parts[0] not in ('results', 'figures') or '..' in parts or path.resolve() != path:
            raise ValueError('Unsafe/symlink cleanup target: '+str(path))
        paths.append(path)
    removed = []
    for path in paths:
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
        else:
            continue
        removed.append(str(path))
        print('DELETED '+str(path), flush=True)
    _json(run/'cleanup_done.json', dict(removed=removed))
    print('Cleanup complete. Valid single-subject AUC and raw data were preserved.')


def submit(run):
    run, plan = _load(run)
    if not (run/'cleanup_done.json').is_file():
        raise ValueError('Run the explicit clean-old command first; see cleanup_paths.txt')
    registry = run/'submission.json'
    jobs = json.loads(registry.read_text()) if registry.exists() else {}
    stages = ['single', 'group'] + (['channel'] if plan['channel_tasks'] else [])
    if all(jobs.get(stage+'_job') for stage in stages):
        raise ValueError('This run is already submitted: '+str(jobs))
    for stage in stages:
        key = stage+'_job'
        if jobs.get(key):
            continue  # Resume a failed second sbatch without duplicating the first array.
        count = len(plan[stage+'_tasks'])
        argv = ['sbatch', '--parsable', '--job-name=conf-ge-'+stage,
                '--array=0-%d%%%d' % (count-1, plan['parallel']), '--chdir='+str(run),
                '--output='+str(run/'logs'/(stage+'_%A_%a.out')),
                '--error='+str(run/'logs'/(stage+'_%A_%a.err'))]
        if stage == 'group':
            argv.append('--dependency=afterok:'+jobs['single_job'])
        elif stage == 'channel':
            argv.append('--dependency=afterok:'+jobs['group_job'])
        argv += [str(run/'run_tasks.sh'), str(run), stage]
        result = subprocess.run(argv, check=True, capture_output=True, text=True)
        if result.stderr.strip():
            print(result.stderr, file=sys.stderr)
        identity = result.stdout.strip()
        if not re.fullmatch(r'\d+(;[^\s]+)?', identity):
            raise ValueError('Unexpected sbatch output: '+identity)
        jobs[key] = identity.split(';')[0]
        _json(registry, jobs)
        print('SUBMITTED %s tasks=%d JobID=%s' % (stage, count, jobs[key]), flush=True)
    print('Logs: '+str(run/'logs'))
    return jobs


def run_task(run, stage, index):
    run, plan = _load(run)
    if stage not in ('single', 'group', 'channel') or not 0 <= index < len(plan[stage+'_tasks']):
        raise ValueError('Invalid task index')
    task = plan[stage+'_tasks'][index]
    marker = run/(stage+'_'+str(index)+'.done')
    marker.unlink(missing_ok=True)
    print('START '+json.dumps(task, sort_keys=True), flush=True)
    for argv in commands(plan, task):
        print('COMMAND '+shlex.join(argv), flush=True)
        result = subprocess.run(argv, cwd=str(Path(argv[2]).parent))
        if result.returncode:
            print('[ERROR] exit=%d %s' % (result.returncode, shlex.join(argv)), file=sys.stderr, flush=True)
            return result.returncode
    marker.write_text('DONE\n', encoding='utf-8')
    print('DONE '+json.dumps(task, sort_keys=True), flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    prepare_parser = sub.add_parser('prepare')
    prepare_parser.add_argument('--root', type=Path, default=Path('/home/ChenQi_13/xiangmu'))
    prepare_parser.add_argument('--python', type=Path, default=Path('/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python'))
    prepare_parser.add_argument('--parallel', type=int, default=4)
    for action in ('clean-old', 'submit'):
        sub.add_parser(action).add_argument('run', type=Path)
    run_parser = sub.add_parser('run')
    run_parser.add_argument('run', type=Path)
    run_parser.add_argument('stage', choices=('single', 'group', 'channel'))
    run_parser.add_argument('index', type=int)
    args = parser.parse_args(argv)
    if args.action == 'prepare':
        print(prepare(args.root, args.python, args.parallel))
    elif args.action == 'clean-old':
        clean_old(args.run)
    elif args.action == 'submit':
        submit(args.run)
    else:
        return run_task(args.run, args.stage, args.index)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
