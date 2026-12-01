"""Selective recovery scheduler checks; no EEG fitting or live Slurm calls."""
import importlib.util
import json
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))


def load():
    spec = importlib.util.spec_from_file_location('resume_scheduler', BASE/'resume_dot_line_loso.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ResumeSchedulerTests(unittest.TestCase):
    def setUp(self):
        self.m = load()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root/'scripts/py/dot_line_loso_run_original'
        self.source.mkdir(parents=True)
        self.bundles = {}
        self.cohorts = {}
        self.states = {}
        for category in ('discrete', 'nondiscrete'):
            folder = self.root/'scripts/py'/('frozen_'+category)
            folder.mkdir()
            self.bundles[category] = dict(folder=folder, subjects=['sub1', 'sub2'],
                settings={}, resources=dict(cpus=4, mem_gb=32, wall_time='100:00:00', account='ChenQi_13'))
            for lock in ('s1', 's2'):
                self.cohorts[category, lock] = dict(cohort_id=category+'_'+lock)
                for subject in ('sub1', 'sub2'):
                    for direction in ('dot_to_line', 'line_to_dot'):
                        self.states[category, lock, subject, direction] = 'done'

    def plan(self):
        with patch.object(self.m.audit, 'load_bundles', return_value=self.bundles), \
             patch.object(self.m.audit, 'audit_cohort', side_effect=lambda root,bundle,lock:self.cohorts[bundle['category'],lock]), \
             patch.object(self.m.audit, 'audit_fold', side_effect=lambda root,bundle,lock,subject,direction,cohort:self.states[bundle['category'],lock,subject,direction]):
            for category, bundle in self.bundles.items(): bundle['category'] = category
            return self.m.make_plan(self.root, self.source, parallel=4)

    def test_successful_and_single_class_skips_are_not_selected(self):
        self.states['discrete','s1','sub1','line_to_dot'] = 'skipped'
        self.states['nondiscrete','s2','sub2','dot_to_line'] = 'retry'
        plan = self.plan()
        self.assertEqual(plan['tasks']['prepare'], [])
        self.assertEqual(plan['tasks']['fold'], [])
        self.assertEqual(plan['completed'], dict(done=7, skipped=1))
        self.assertEqual(plan['tasks']['group'], [dict(category='discrete')])

    def test_missing_prepare_only_retries_its_own_cohort(self):
        self.cohorts['discrete','s1'] = None
        for subject in ('sub1','sub2'):
            for direction in ('dot_to_line','line_to_dot'):
                self.states['discrete','s1',subject,direction] = 'retry'
        plan = self.plan()
        self.assertEqual(len(plan['tasks']['prepare']), 1)
        self.assertEqual(len(plan['tasks']['fold']), 4)
        self.assertEqual(plan['tasks']['prepare'][0]['lock'], 's1')

    def test_submission_skips_empty_arrays_and_attaches_group_after_fold(self):
        plan = self.plan()
        plan['tasks']['fold'] = [dict(category='discrete', lock='s1', subject='sub1', direction='dot_to_line')]
        work = self.root/'resume'; work.mkdir()
        calls = []
        def command(args):
            calls.append(args)
            return str(9000+len(calls))+';cluster'
        with patch.object(self.m, 'command', side_effect=command):
            ids = self.m.submit_plan(plan, work)
        self.assertEqual(ids, dict(fold='9001', group='9002'))
        self.assertEqual(len(calls), 2)
        self.assertIn('--array=0-0%4', calls[0])
        self.assertIn('--dependency=afterok:9001', calls[1])
        self.assertEqual((work/'job_ids.txt').read_text().splitlines(), ['fold=9001','group=9002'])

    def test_all_folds_complete_only_submits_discrete_group_task(self):
        plan = self.plan()
        work = self.root/'resume'; work.mkdir()
        with patch.object(self.m, 'command', return_value='9100') as run:
            ids = self.m.submit_plan(plan, work)
        self.assertEqual(ids, dict(group='9100'))
        self.assertEqual(run.call_count, 1)
        self.assertIn('--array=0-0%4', run.call_args.args[0])
        self.assertFalse(any(a.startswith('--dependency') for a in run.call_args.args[0]))

    def test_partial_submission_ids_survive_a_later_failure(self):
        plan = self.plan()
        plan['tasks']['fold'] = [dict(category='discrete')]
        work = self.root/'resume'; work.mkdir()
        with patch.object(self.m, 'command', side_effect=['9200', RuntimeError('sbatch failed')]):
            with self.assertRaises(RuntimeError): self.m.submit_plan(plan, work)
        self.assertEqual((work/'job_ids.txt').read_text().strip(), 'fold=9200')

    def test_active_running_or_viable_pending_is_never_cancelled(self):
        for state, reason in [('RUNNING','None'), ('PENDING','Priority'), ('PENDING','Dependency')]:
            with self.subTest(state=state), patch.object(self.m, 'queue', return_value=[
                dict(master='123926', job='123926_4', name='dl-loso-fold', state=state, reason=reason)]), \
                patch.object(self.m, 'command') as run:
                with self.assertRaises(RuntimeError):
                    self.m.settle_old_jobs(self.root, self.source, owned={'123926'}, dry_run=False)
                run.assert_not_called()

    def test_only_owned_permanently_blocked_pending_tasks_are_cancelled(self):
        blocked = dict(master='123926', job='123926_4', name='dl-loso-fold', state='PENDING', reason='(DependencyNeverSatisfied)')
        with patch.object(self.m, 'queue', side_effect=[[blocked], [blocked], []]), \
             patch.object(self.m, 'command', return_value='') as run:
            cancelled = self.m.settle_old_jobs(self.root, self.source, owned={'123926'}, dry_run=False)
        self.assertEqual(cancelled, ['123926_4'])
        self.assertEqual(run.call_args.args[0], ['scancel','123926_4'])

    def test_another_loso_batch_is_never_cancelled(self):
        blocked = dict(master='777777', job='777777_1', name='dl-loso-fold', state='PENDING', reason='DependencyNeverSatisfied')
        with patch.object(self.m, 'queue', return_value=[blocked]), patch.object(self.m, 'command') as run:
            with self.assertRaises(RuntimeError):
                self.m.settle_old_jobs(self.root, self.source, owned={'123926'}, dry_run=False)
        run.assert_not_called()

    def test_historical_nondiscrete_elements_are_not_cancelled(self):
        (self.source/'job_ids.txt').write_text('fold=123926\n')
        (self.source/'fold_tasks.txt').write_text(
            'proc_sub1_s1_w1_dot_to_line_discrete.sh\n'
            'proc_sub3_s1_w1_dot_to_line_nondiscrete.sh\n')
        row = dict(master='123926', job='123926_1', name='dl-loso-fold',
                   state='PENDING', reason='DependencyNeverSatisfied')
        with patch.object(self.m, 'queue', return_value=[row]), patch.object(self.m, 'command') as run:
            self.assertEqual(self.m.settle_old_jobs(self.root, self.source), [])
        run.assert_not_called()

    def test_fold_completed_while_waiting_is_kept_by_worker(self):
        plan = self.plan()
        plan['tasks']['fold'] = [dict(category='discrete', lock='s1', subject='sub1', direction='dot_to_line', shell='must-not-run.sh')]
        plan['snapshot_sha256'] = {}
        work = self.root/'resume'; (work/'markers').mkdir(parents=True)
        (work/'plan.json').write_text(json.dumps(plan))
        with patch.object(self.m.audit, 'load_bundles', return_value=self.bundles), \
             patch.object(self.m.audit, 'audit_cohort', return_value=self.cohorts['discrete','s1']), \
             patch.object(self.m.audit, 'audit_fold', return_value='done'), \
             patch.object(self.m.subprocess, 'run') as engine:
            self.m.worker(work/'plan.json', 'fold', 0)
        engine.assert_not_called()
        self.assertTrue((work/'markers/fold_0.done').is_file())
        self.assertFalse((self.source/'markers').exists())

    def test_retry_worker_requires_a_valid_success_after_engine_exit(self):
        plan = self.plan()
        plan['tasks']['fold'] = [dict(category='discrete', lock='s1', subject='sub1', direction='dot_to_line', shell='retry.sh')]
        plan['snapshot_sha256'] = {}
        work = self.root/'resume'; (work/'markers').mkdir(parents=True)
        (work/'plan.json').write_text(json.dumps(plan))
        with patch.object(self.m.audit, 'load_bundles', return_value=self.bundles), \
             patch.object(self.m.audit, 'audit_cohort', return_value=self.cohorts['discrete','s1']), \
             patch.object(self.m.audit, 'audit_fold', side_effect=['retry','retry']), \
             patch.object(self.m.subprocess, 'run') as engine:
            with self.assertRaises(RuntimeError): self.m.worker(work/'plan.json', 'fold', 0)
        self.assertEqual(engine.call_count, 1)
        self.assertTrue((work/'markers/fold_0.failed').is_file())


if __name__ == '__main__':
    unittest.main()
