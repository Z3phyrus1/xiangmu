"""Resume unfinished frozen discrete LOSO folds, then run its group analysis."""
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

import loso_resume_audit as audit

DIRECTIONS = ('dot_to_line', 'line_to_dot')
CATEGORIES = ('discrete',)


def command(args):
    process = subprocess.run([str(arg) for arg in args], text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE)
    if process.returncode:
        raise RuntimeError('Command failed: '+shlex.join([str(arg) for arg in args])+'\n'+process.stderr)
    return process.stdout.strip()


def queue():
    output = command(['squeue', '-a', '-h', '-r', '-u', os.environ.get('USER', ''),
                      '-o', '%F|%i|%j|%T|%R'])
    rows = []
    for line in output.splitlines():
        fields = line.split('|', 4)
        if len(fields) != 5:
            raise RuntimeError('Unexpected queue record: '+line)
        master, job, name, state, reason = fields
        if name.startswith('dl-loso-'):
            rows.append(dict(master=master, job=job, name=name, state=state, reason=reason))
    return rows


def owned_job_ids(root, source_run):
    directories = [Path(source_run)]
    for path in (Path(root)/'scripts/py').glob('dot_line_loso_resume_*'):
        reference = path/'source_run.txt'
        if reference.is_file() and Path(reference.read_text().strip()).resolve() == Path(source_run).resolve():
            directories.append(path)
    owned = set()
    for directory in directories:
        path = directory/'job_ids.txt'
        if path.is_file():
            for line in path.read_text().splitlines():
                stage, value = line.split('=', 1)
                if stage not in ('prepare', 'fold', 'group') or not re.fullmatch(r'[0-9]+', value):
                    raise RuntimeError('Invalid job ID record: '+str(path))
                owned.add(value)
    return owned


def settle_old_jobs(root, source_run, *, owned=None, dry_run=False):
    """Only replace this run's permanently blocked pending fold/group elements."""
    owned = owned_job_ids(root, source_run) if owned is None else owned
    # Historical arrays can contain both cohorts. Leave their other elements alone.
    unselected = set()
    directories = [Path(source_run)]
    for directory in (Path(root) / 'scripts/py').glob('dot_line_loso_resume_*'):
        reference = directory / 'source_run.txt'
        if reference.is_file() and Path(reference.read_text().strip()).resolve() == Path(source_run).resolve():
            directories.append(directory)
    for directory in directories:
        ids_path = directory / 'job_ids.txt'
        if not ids_path.is_file():
            continue
        saved_plan = directory / 'plan.json'
        tasks = audit.read_json(saved_plan).get('tasks') if saved_plan.is_file() else None
        for line in ids_path.read_text().splitlines():
            stage, master = line.split('=', 1)
            if tasks is not None:
                categories = [task['category'] for task in tasks.get(stage, [])]
            else:
                task_path = directory / (stage + '_tasks.txt')
                categories = ['nondiscrete' if re.search(r'/3\.decoding_nondiscrete/|_nondiscrete\.sh$',
                              entry.replace('\\', '/')) else 'discrete'
                              for entry in task_path.read_text().splitlines()] if task_path.is_file() else []
            unselected.update(master + '_' + str(index) for index, category in enumerate(categories)
                              if category not in CATEGORIES)
    def selected_queue():
        return [row for row in queue() if row['job'] not in unselected]
    def blocked(row):
        return (row['master'] in owned and row['state'] == 'PENDING'
                and 'DependencyNeverSatisfied' in row['reason']
                and row['name'] in ('dl-loso-fold', 'dl-loso-group'))
    rows = selected_queue()
    unsafe = [row for row in rows if not blocked(row)]
    if unsafe:
        raise RuntimeError('LOSO tasks are still running or may start; no tasks cancelled or submitted.\n'
                           +json.dumps(unsafe, indent=2)+'\nWait for them to finish, then resume again.')
    selected = [row['job'] for row in rows]
    if not selected or dry_run:
        return selected
    # A second observation protects against a state change during the audit.
    current = selected_queue()
    if any(not blocked(row) for row in current) or {row['job'] for row in current} != set(selected):
        raise RuntimeError('Queue changed during recovery planning; rerun without submitting duplicates.')
    if any(not re.fullmatch(r'[0-9]+(?:_[0-9]+)?', job) for job in selected):
        raise RuntimeError('Unexpected array element ID')
    command(['scancel']+selected)
    for attempt in range(10):
        remaining = selected_queue()
        if not remaining:
            return selected
        if any(row['job'] not in selected for row in remaining):
            raise RuntimeError('Another LOSO batch appeared; recovery stopped.')
        time.sleep(1)
    raise RuntimeError('Cancelled blocked tasks are still visible; wait and retry.')


def make_plan(root, source_run, *, parallel=4):
    bundles = audit.load_bundles(root, source_run)
    tasks = dict(prepare=[], fold=[], group=[])
    counts = dict(done=0, skipped=0)
    cohort_ids, rows, resources = {}, [], None
    for category in CATEGORIES:
        bundle = dict(bundles[category], category=category)
        this_resources = bundle['resources']
        if resources is not None and this_resources != resources:
            raise RuntimeError('Frozen category resources differ')
        resources = this_resources
        for lock in ('s1', 's2'):
            print('[AUDIT] {} {}'.format(category, lock), flush=True)
            cohort = audit.audit_cohort(root, bundle, lock)
            cohort_ids[category+'_'+lock] = None if cohort is None else cohort['cohort_id']
            if cohort is None:
                tasks['prepare'].append(dict(category=category, lock=lock,
                    shell=str(bundle['folder']/('proc_prepare_{}_w1_{}.sh'.format(lock, category)))))
            for subject in bundle['subjects']:
                for direction in DIRECTIONS:
                    status = audit.audit_fold(root, bundle, lock, subject, direction, cohort)
                    row = dict(category=category, lock=lock, subject=subject, direction=direction, status=status)
                    rows.append(row)
                    if status in counts:
                        counts[status] += 1
                    else:
                        if status != 'retry':
                            raise RuntimeError('Unknown audit outcome: '+str(status))
                        task = dict(row)
                        task['shell'] = str(bundle['folder']/('proc_{}_{}_w1_{}_{}.sh'.format(
                            subject, lock, direction, category)))
                        tasks['fold'].append(task)
        tasks['group'].append(dict(category=category))
    return dict(schema='dot-line-loso-resume-v1', root=str(Path(root).resolve()),
                source_run=str(Path(source_run).resolve()), python=sys.executable,
                parallel=parallel, tasks=tasks, completed=counts, cohort_ids=cohort_ids,
                resources=resources, audit_rows=rows)


def snapshot(plan, work):
    """Freeze the retry tool and group readers; keep original generated jobs intact."""
    root, source = Path(plan['root']), Path(plan['source_run'])
    bundles = audit.load_bundles(root, source)
    snap = work/'snapshot'
    snap.mkdir()
    for name in ('resume_dot_line_loso.py', 'loso_resume_audit.py'):
        shutil.copy2(Path(__file__).with_name(name), snap/name)
    for category in CATEGORIES:
        folder = snap/('3.decoding_'+category)
        folder.mkdir()
        frozen = bundles[category]['folder']
        for name in ('common_settings.py', 'utils.py', 'eeg_baseline.py'):
            shutil.copy2(frozen/name, folder/name)
        # The frozen preparation Python contains the same complete 44 engine,
        # with the original project/cohort/model constants already embedded.
        shutil.copy2(frozen/('prepare_s1_w1_'+category+'.py'), folder/'44.0.cross_subject_dot_line_loso.py')
        live = root/'scripts/py'/('3.decoding_'+category)
        for name in ('45.0.group_dot_line_loso.py', 'group_plot_style.py'):
            shutil.copy2(live/name, folder/name)
        group_text = (folder/'45.0.group_dot_line_loso.py').read_text(encoding='utf-8-sig')
        helper_text = (folder/'group_plot_style.py').read_text(encoding='utf-8-sig')
        if 'save_sliding_figure' in group_text and 'def save_sliding_figure(' not in helper_text:
            raise RuntimeError('Mixed old/new group plot files: synchronize matching 45.0 and group_plot_style first')
    plan['snapshot_sha256'] = {}
    for path in snap.rglob('*.py'):
        compile(path.read_text(encoding='utf-8-sig'), str(path), 'exec')
        plan['snapshot_sha256'][path.relative_to(work).as_posix()] = audit.sha256(path)
    # Keep the original permutation count, even if it was overridden at launch.
    text = (source/'run_group.sh').read_text(encoding='utf-8-sig')
    matches = re.findall(r'^PERMUTATIONS=([0-9]+)$', text, flags=re.M)
    if len(matches) != 1 or int(matches[0]) < 1:
        raise RuntimeError('Cannot recover the original group permutation count')
    plan['permutations'] = int(matches[0])


def write_workers(plan, work):
    (work/'logs').mkdir(exist_ok=True)
    (work/'markers').mkdir(exist_ok=True)
    for stage in ('prepare', 'fold', 'group'):
        script = '#!/bin/bash -l\nset -eo pipefail\n'
        script += 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1\n'
        args = [plan['python'], '-u', str(work/'snapshot/resume_dot_line_loso.py'),
                '--worker', str(work/'plan.json'), '--stage', stage, '--index']
        script += 'exec '+shlex.join(args)+' "${SLURM_ARRAY_TASK_ID:?Missing array index}"\n'
        with (work/('run_'+stage+'.sh')).open('w', encoding='utf-8', newline='\n') as stream:
            stream.write(script)


def submit_plan(plan, work):
    ids = {}
    resources = plan['resources']
    dependency = None
    for stage in ('prepare', 'fold', 'group'):
        count = len(plan['tasks'][stage])
        if not count:
            continue
        args = ['sbatch', '--parsable', '--job-name=dl-loso-'+stage,
                '--array=0-{}%{}'.format(count-1, plan['parallel']),
                '--account='+resources['account'], '--nodes=1', '--ntasks=1',
                '--cpus-per-task='+str(resources['cpus'] if stage == 'fold' else 1),
                '--mem={}G'.format(16 if stage == 'group' else resources['mem_gb']),
                '--time='+resources['wall_time'], '--chdir='+str(work),
                '--output='+str(work/'logs'/(stage+'_%A_%a.out')),
                '--error='+str(work/'logs'/(stage+'_%A_%a.err'))]
        if dependency:
            args.append('--dependency=afterok:'+dependency)
        args.append(str(work/('run_'+stage+'.sh')))
        job = command(args).split(';', 1)[0]
        if re.fullmatch(r'[0-9]+', job) is None:
            raise RuntimeError('Invalid sbatch response: '+job)
        ids[stage] = job
        dependency = job
        with (work/'job_ids.txt').open('a', encoding='utf-8') as stream:
            stream.write(stage+'='+job+'\n')
        (Path(plan['root'])/'scripts/py/latest_dot_line_loso_resume_run.txt').write_text(str(work)+'\n')
        print('Submitted {}: {} tasks, Job ID {}'.format(stage, count, job), flush=True)
    return ids


def _expected_cohort(plan, work, category, lock, cohort):
    key = category+'_'+lock
    expected = plan['cohort_ids'][key]
    if expected is None:
        resolved = work/'markers'/('cohort_'+key+'.json')
        if not resolved.is_file():
            raise RuntimeError('Preparation has not recorded a validated cohort: '+key)
        expected = audit.read_json(resolved)['cohort_id']
    if cohort is None or cohort['cohort_id'] != expected:
        raise RuntimeError('Frozen cohort changed during recovery: '+key)


def worker(plan_path, stage, index):
    path = Path(plan_path).resolve()
    work, plan = path.parent, audit.read_json(path)
    if stage not in ('prepare', 'fold', 'group') or index is None or index < 0:
        raise ValueError('Invalid recovery worker stage/index')
    marker = work/'markers'/('{}_{}'.format(stage, index))
    try:
        for name, digest in plan['snapshot_sha256'].items():
            if audit.sha256(work/name) != digest:
                raise RuntimeError('Recovery source changed: '+name)
        task = plan['tasks'][stage][index]
        root = Path(plan['root'])
        bundle = dict(audit.load_bundles(root, Path(plan['source_run']))[task['category']], category=task['category'])
        print('START {} {} {}'.format(stage, index, task), flush=True)
        if stage in ('prepare', 'fold'):
            cohort = audit.audit_cohort(root, bundle, task['lock'])
            if stage == 'prepare':
                if cohort is None:
                    subprocess.run(['bash', task['shell']], check=True)
                    cohort = audit.audit_cohort(root, bundle, task['lock'])
                if cohort is None:
                    raise RuntimeError('Preparation did not produce a valid cohort')
                destination = work/'markers'/('cohort_{}_{}.json'.format(task['category'], task['lock']))
                destination.write_text(json.dumps(dict(cohort_id=cohort['cohort_id'])), encoding='utf-8')
            else:
                _expected_cohort(plan, work, task['category'], task['lock'], cohort)
                status = audit.audit_fold(root, bundle, task['lock'], task['subject'], task['direction'], cohort)
                if status == 'retry':
                    subprocess.run(['bash', task['shell']], check=True)
                    status = audit.audit_fold(root, bundle, task['lock'], task['subject'], task['direction'], cohort)
                    if status not in ('done', 'skipped'):
                        raise RuntimeError('Retry did not produce a completed fold')
                else:
                    print('KEEP completed fold: '+status, flush=True)
        else:
            for lock in ('s1', 's2'):
                cohort = audit.audit_cohort(root, bundle, lock)
                _expected_cohort(plan, work, task['category'], lock, cohort)
                for subject in bundle['subjects']:
                    for direction in DIRECTIONS:
                        if audit.audit_fold(root, bundle, lock, subject, direction, cohort) == 'retry':
                            raise RuntimeError('Unfinished fold remains; group analysis stopped')
            entry = work/'snapshot'/('3.decoding_'+task['category'])/'45.0.group_dot_line_loso.py'
            subprocess.run([plan['python'], '-u', str(entry), '--project-root', str(root),
                            '--n-permutations', str(plan['permutations'])], check=True)
        marker.with_suffix('.done').write_text('DONE\n', encoding='utf-8')
        marker.with_suffix('.exitcode').write_text('0\n')
        print('DONE {} {}'.format(stage, index), flush=True)
    except BaseException as exc:
        marker.with_suffix('.failed').write_text(str(exc)+'\n', encoding='utf-8')
        marker.with_suffix('.exitcode').write_text('1\n')
        raise


@contextmanager
def submit_lock(root):
    path = Path(root)/'scripts/py/.dot_line_loso_submit.lock'
    try:
        path.mkdir()
    except FileExistsError:
        raise RuntimeError('Another LOSO submission is being prepared')
    try:
        yield
    finally:
        path.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--run', type=Path)
    parser.add_argument('--parallel', type=int, default=4)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--stage', choices=('prepare', 'fold', 'group'))
    parser.add_argument('--index', type=int)
    args = parser.parse_args()
    if args.worker is not None:
        return worker(args.worker, args.stage, args.index)
    if args.parallel < 1:
        raise ValueError('--parallel must be positive')
    root = args.project_root.resolve()
    source = (args.run or Path((root/'scripts/py/latest_dot_line_loso_run.txt').read_text().strip())).resolve()
    if source.parent != root/'scripts/py' or not source.is_dir():
        raise ValueError('Original run must be an existing directory directly inside project scripts/py')
    with submit_lock(root):
        # First observation rejects viable/running batches before expensive audit.
        settle_old_jobs(root, source, dry_run=True)
        plan = make_plan(root, source, parallel=args.parallel)
        work = Path(tempfile.mkdtemp(prefix='dot_line_loso_resume_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_',
                                    dir=str(root/'scripts/py')))
        (work/'source_run.txt').write_text(str(source)+'\n', encoding='utf-8')
        snapshot(plan, work)
        (work/'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
        write_workers(plan, work)
        with (work/'fold_audit.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['category','lock','subject','direction','status'])
            writer.writeheader(); writer.writerows(plan['audit_rows'])
        print('Preserved: {} done, {} legitimate skips'.format(plan['completed']['done'], plan['completed']['skipped']))
        print('Selected: {} preparations, {} folds, {} group tasks'.format(
            len(plan['tasks']['prepare']), len(plan['tasks']['fold']), len(plan['tasks']['group'])))
        print('Recovery logs: '+str(work/'logs'), flush=True)
        if args.dry_run:
            print('DRY RUN: no tasks cancelled or submitted')
            return
        cancelled = settle_old_jobs(root, source)
        (work/'cancelled_blocked_tasks.json').write_text(json.dumps(cancelled), encoding='utf-8')
        submit_plan(plan, work)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print('[ERROR] '+str(error), file=sys.stderr, flush=True)
        raise SystemExit(1)
