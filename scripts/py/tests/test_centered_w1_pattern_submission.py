"""Centered-pattern scheduler/worker tests without EEG fitting or live Slurm."""
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


BASE = Path(__file__).resolve().parents[1]
MODULE = BASE / 'submit_centered_w1_patterns.py'


class CenteredPatternSubmissionTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(MODULE.is_file(), 'centered pattern launcher is not implemented')
        spec = importlib.util.spec_from_file_location('centered_pattern_scheduler_test', MODULE)
        self.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.m)
        self.temp = tempfile.TemporaryDirectory(prefix='centered patterns ')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.base = self.root / 'scripts/py'
        self.members = ['sub2', 'sub9']
        self.times = np.array([-.01, 0., .01, .02])
        self.make_sources('discrete')
        self.condition('discrete', 's1')

    def write(self, path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8', newline='\n') as handle:
            handle.write(text)

    def make_sources(self, category):
        folder = self.base / ('3.decoding_' + category)
        body = ("import json,os,sys\nfrom pathlib import Path\nimport common_settings as CS\nimport utils\n"
                "def main():\n"
                "    Path(CS.PROJECT_ROOT,'seen.json').write_text(json.dumps(dict(argv=sys.argv,cwd=os.getcwd(),"
                "source=__file__,root=CS.PROJECT_ROOT,clean=CS.CLEAN_EEG_ROOT,behavior=CS.BEHAVIOR_DIR,"
                "results=CS.RESULTS_ROOT,figures=CS.FIGURES_ROOT,utils_root=utils.CS.PROJECT_ROOT)))\n"
                "    return {'patterns':'mock'}\n")
        self.write(folder / '3.0.single_subject_sliding_all.py', body)
        self.write(folder / '31.0.group_pattern_topomaps.py', 'def main():\n    return 0\n')
        self.write(folder / 'common_settings.py', "PROJECT_ROOT='wrong'\n")
        self.write(folder / 'utils.py', 'import common_settings as CS\n')
        self.write(folder / 'eeg_baseline.py', '# immutable baseline\n')
        self.write(folder / 'generalization.py', '# immutable dependency\n')

    def condition(self, category, lock, significant=True):
        condition = lock + '_w1_sliding'
        root = self.root / 'results' / ('group_sliding_permutation_cluster_' + category)
        folder = root / condition
        folder.mkdir(parents=True, exist_ok=True)
        p = .01 if significant else .5
        summary = dict(condition=condition, status='done', n_subjects=2, subjects=','.join(self.members),
                       n_clusters=1, n_sig_clusters_p05=int(p < .05), min_cluster_p=p)
        with (root / (condition + '_summary_' + category + '.csv')).open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary)); writer.writeheader(); writer.writerow(summary)
        cluster = dict(cluster_index=0, cluster_p=p, significant_p05=int(p < .05), start_index=1, end_index=3,
                       start_time=0., end_time=.02, n_timepoints=3)
        with (folder / (condition + '_clusters_' + category + '.csv')).open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(cluster)); writer.writeheader(); writer.writerow(cluster)
        np.savez_compressed(folder / (condition + '_group_cluster_perm_' + category + '.npz'),
                            condition=condition, subjects=self.members, times=self.times, cluster_p_values=[p], alpha=.05,
                            data=np.full((len(self.members), len(self.times)), .6))
        for subject in self.members + ['sub99']:
            path = self.score(category, lock, subject)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, scores_mean=np.full(4, .6), scores_raw=np.full((3, 4), .6), times=self.times)
            self.write(path.with_name(path.name.replace('_scores_', '_behavior_')).with_suffix('.csv'), 'trial,label\n1,0\n')

    def score(self, category='discrete', lock='s1', subject='sub2'):
        return (self.root / 'results' / ('decoding_idsess_' + category) / subject
                / (subject + '_' + lock + '_w1_sliding_scores_' + category + '.npz'))

    def plan(self, locks=('s1',)):
        return self.m.make_plan(self.root, locks=list(locks), categories=['discrete'], parallel=8)

    def work(self, plan):
        work = self.base / 'centered_w1_patterns_fixture'
        work.mkdir()
        self.m.snapshot(plan, work)
        self.m.write_workers(plan, work)
        self.write(work / 'plan.json', json.dumps(plan))
        return work

    def test_plan_uses_exact_group_members_and_does_not_select_other_subjects(self):
        plan = self.plan()
        self.assertEqual([row['subject'] for row in plan['tasks']['subject']], self.members)
        self.assertEqual(len(plan['tasks']['group']), 1)
        self.assertEqual(plan['parallel'], 8)
        self.assertIn(str(self.score()), plan['protected_sha256'])
        self.assertFalse(any(row.get('subject') == 'sub99' for row in plan['tasks']['subject']))

    def test_changed_subject_auc_curve_cannot_reuse_old_group_cluster(self):
        np.savez_compressed(self.score(), scores_mean=np.full(4, .7), scores_raw=np.full((3, 4), .7), times=self.times)
        with self.assertRaisesRegex(ValueError, '4.0|curve|AUC'):
            self.plan()

    def test_afterok_resources_and_incremental_job_records(self):
        plan = self.plan(); work = self.work(plan)
        with patch.object(self.m, 'command', side_effect=['701;cluster', '702']) as submit:
            ids = self.m.submit_plan(plan, work)
        self.assertEqual(ids, {'subject': '701', 'group': '702'})
        first, second = [call.args[0] for call in submit.call_args_list]
        self.assertIn('--array=0-1%8', first)
        self.assertIn('--cpus-per-task=1', first)
        self.assertIn('--mem=16G', first)
        self.assertIn('--account=ChenQi_13', first)
        self.assertIn('--dependency=afterok:701', second)
        self.assertEqual((work / 'job_ids.txt').read_text().splitlines(), ['subject=701', 'group=702'])
        self.assertEqual(Path((self.base / 'latest_centered_w1_patterns_run.txt').read_text().strip()), work)
        self.assertTrue((work / 'run_subject.sh').read_text().startswith('#!/bin/bash -l\n'))

    def test_missing_condition_is_skipped_and_zero_cluster_has_no_subject_array(self):
        self.condition('discrete', 's1', significant=False)
        plan = self.plan(locks=('s1', 'r1'))
        self.assertEqual(plan['tasks']['subject'], [])
        self.assertEqual(len(plan['tasks']['group']), 1)
        self.assertTrue(plan['skips'])
        work = self.work(plan)
        with patch.object(self.m, 'command', return_value='703') as submit:
            self.m.submit_plan(plan, work)
        self.assertEqual(submit.call_count, 1)
        self.assertFalse(any(arg.startswith('--dependency') for arg in submit.call_args.args[0]))
        self.assertIn('--array=0-0%8', submit.call_args.args[0])

    def test_active_guard_allows_loso_but_blocks_other_pattern_sources(self):
        for name in ('w1-patterns', 'w1-pattern-group', 'conf-ge-single', 'conf-ge-channel', 'group-replot-all'):
            with self.subTest(name=name), patch.object(self.m, 'command', return_value='10|10_0|' + name + '|RUNNING'):
                with self.assertRaises(RuntimeError):
                    self.m.ensure_no_active_jobs()
        with patch.object(self.m, 'command', return_value='11|11_0|dl-loso-fold|RUNNING'):
            self.m.ensure_no_active_jobs()

    def test_frozen_execution_uses_only_patterns_cli_real_cwd_and_absolute_settings(self):
        plan = self.plan(); work = self.work(plan)
        task = plan['tasks']['subject'][0]
        self.m.execute_entry(plan, work, task, 'subject')
        seen = json.loads((self.root / 'seen.json').read_text())
        self.assertEqual(seen['cwd'], str(self.base / '3.decoding_discrete'))
        self.assertEqual(seen['root'], str(self.root))
        self.assertEqual(seen['utils_root'], str(self.root))
        self.assertEqual(seen['clean'], str(self.root / 'data/clean_discrete'))
        self.assertEqual(seen['behavior'], str(self.root / 'data/behavior_for_behavior'))
        self.assertIn('/snapshot/3.decoding_discrete/', Path(seen['source']).as_posix())
        args = seen['argv']
        self.assertEqual(args[args.index('--analysis') + 1], 'selected_patterns_only')
        self.assertEqual(args[args.index('--decode-type') + 1], 'w1')
        self.assertEqual(args[args.index('--n-jobs') + 1], '1')
        self.assertNotIn('sliding_all', args)

    def test_worker_rejects_changed_scientific_source_before_execution(self):
        plan = self.plan(); work = self.work(plan)
        with self.score().open('ab') as handle:
            handle.write(b'changed')
        with patch.object(self.m, 'execute_entry') as execute:
            with self.assertRaisesRegex(RuntimeError, 'changed|SHA'):
                self.m.worker(work / 'plan.json', 'subject', 0)
        execute.assert_not_called()
        self.assertFalse((work / 'markers/subject/0.done').exists())
        self.assertTrue((work / 'markers/subject/0.failed').exists())

    def test_worker_rejects_changed_snapshot_and_checks_scientific_source_after_run(self):
        plan = self.plan(); work = self.work(plan)
        frozen = work / 'snapshot/3.decoding_discrete/utils.py'
        frozen.write_text('# changed\n', encoding='utf-8')
        with patch.object(self.m, 'execute_entry') as execute:
            with self.assertRaises(RuntimeError):
                self.m.worker(work / 'plan.json', 'subject', 0)
        execute.assert_not_called()
        # Restore the exact snapshot, then simulate an accidental source write.
        frozen.write_bytes((self.base / '3.decoding_discrete/utils.py').read_bytes())
        def changes_source(*args):
            with self.score().open('ab') as handle:
                handle.write(b'changed during run')
            return {'patterns': 'mock'}
        with patch.object(self.m, 'execute_entry', side_effect=changes_source), \
                patch.object(self.m, 'validate_subject_output', return_value={'proof': 'mock'}):
            with self.assertRaises(RuntimeError):
                self.m.worker(work / 'plan.json', 'subject', 0)
        self.assertFalse((work / 'markers/subject/0.done').exists())

    def test_zero_cluster_group_is_normal_skip_after_31_report(self):
        self.condition('discrete', 's1', significant=False)
        plan = self.plan(); work = self.work(plan)
        task = plan['tasks']['group'][0]
        def group(*args):
            report = self.root / 'results/decoding_pattern_topomaps_discrete/s1_w1_sliding/auto_cluster_selection_discrete.csv'
            self.write(report, 'condition,status\ns1_w1_sliding,no_significant_clusters\n')
            return 0
        with patch.object(self.m, 'execute_entry', side_effect=group):
            self.m.worker(work / 'plan.json', 'group', 0)
        self.assertTrue((work / 'markers/group/0.skipped').exists())
        self.assertEqual((work / 'markers/group/0.exitcode').read_text().strip(), '0')

    def test_dry_run_never_submits_or_changes_latest_pointer(self):
        pointer = self.base / 'latest_centered_w1_patterns_run.txt'
        self.write(pointer, 'previous run\n')
        args = ['submit_centered_w1_patterns.py', '--project-root', str(self.root), '--categories', 'discrete', '--locks', 's1', '--dry-run']
        with patch.object(sys, 'argv', args), patch.object(self.m, 'command') as command:
            self.m.main()
        command.assert_not_called()
        self.assertEqual(pointer.read_text(), 'previous run\n')
        self.assertFalse(list(self.base.glob('centered_w1_patterns_*/job_ids.txt')))


if __name__ == '__main__':
    unittest.main(verbosity=2)
