import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

DRIVER = Path(__file__).resolve().parents[1]/'confidence_correction_slurm.py'
NAMES = ('3.0.single_subject_sliding_all.py', '4.0.group_sliding_all_cluster.py',
         '11.0.single_subject_sliding_confidence_conditioned.py',
         '12.0.group_sliding_confidence_conditioned_paired_ttest.py',
         '12.1.group_sliding_confidence_conditioned_category_comparison.py',
         '13.0.single_subject_generalization_confidence_conditioned.py',
         '14.0.group_generalization_confidence_conditioned_cluster.py',
         '31.0.group_pattern_topomaps.py', '37.0.plot_channel_pattern_and_importance.py')


class CorrectionCommandsTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(DRIVER.is_file(), 'Missing executable confidence correction commands')
        spec = importlib.util.spec_from_file_location('correction_commands', DRIVER)
        self.driver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.driver)
        self.temp = tempfile.TemporaryDirectory(dir=DRIVER.parents[2]/'tmp', prefix='correction_fixture_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for category, subjects in [('discrete', ['sub1', 'sub2']), ('nondiscrete', ['sub3'])]:
            folder = self.root/'scripts/py'/('3.decoding_'+category)
            folder.mkdir(parents=True)
            for name in NAMES:
                (folder/name).write_text('import sys\nprint(sys.argv[1:])\n', encoding='utf-8')
            (folder/'common_settings.py').write_text("CONFIDENCE_LABEL_DEFINITION='abs1 >= sub2.w1'\n", encoding='utf-8')
            (folder/'utils.py').write_text('# fixture\n', encoding='utf-8')
            for subject in subjects:
                (self.root/'data'/('clean_'+category)/subject).mkdir(parents=True)
        shutil.copyfile(DRIVER, self.root/'scripts/py'/DRIVER.name)

    def prepare(self):
        return self.driver.prepare(self.root, Path(sys.executable), parallel=4)

    def test_frozen_jobs_have_correct_scientific_commands_and_optional_37(self):
        old = self.root/'results/cross_task_generalization_discrete/sub1/standard/sub1_s1_to_s2_w1_permutation_importance_discrete.npz'
        old.parent.mkdir(parents=True); old.write_bytes(b'old joint patterns')
        run = self.prepare()
        plan = json.loads((run/'plan.json').read_text())
        self.assertEqual(set(plan['cohorts']), {'discrete'})
        self.assertEqual(len(plan['single_tasks']), 12)  # Two discrete subjects, plus workflow37.
        self.assertEqual(len(plan['group_tasks']), 4)
        all_commands = [cmd for task in plan['single_tasks'] for cmd in self.driver.commands(plan, task)]
        self.assertEqual(sum('--analysis' in c for c in all_commands), 6)
        self.assertTrue(all(task['category'] == 'discrete' for task in
                            plan['single_tasks'] + plan['group_tasks'] + plan['channel_tasks']))
        self.assertTrue(all(c[c.index('--analysis')+1] == 'selected_patterns_only' for c in all_commands if '--analysis' in c))
        self.assertTrue(all('--overwrite' in c for c in all_commands if '13.0.' in Path(c[2]).name))
        self.assertFalse(any('19.0.' in ' '.join(c) or '40.0.' in ' '.join(c) for c in all_commands))

    def test_cleanup_deletes_only_correction_targets_and_preserves_auc(self):
        folder = self.root/'results/decoding_idsess_discrete/sub1'
        folder.mkdir(parents=True)
        score = folder/'sub1_s1_w1_sliding_scores_discrete.npz'; score.write_bytes(b'valid ROC_AUC')
        pattern = folder/'sub1_s1_w1_sliding_patterns_discrete.npz'; pattern.write_bytes(b'wrong sign')
        mixed = folder/'sub1_Task1Resp_Task2Stim_Confidence_Accuracy_scores.npz'; mixed.write_bytes(b'AUC plus historical patterns')
        bad = self.root/'results/cross_task_generalization_discrete/sub1/confidence_conditioned/old.npz'
        bad.parent.mkdir(parents=True); bad.write_bytes(b'old groups')
        keep = self.root/'results/cross_task_generalization_discrete/sub1/standard/keep.npz'
        keep.parent.mkdir(); keep.write_bytes(b'valid other family')
        run = self.prepare()
        self.driver.clean_old(run)
        self.assertFalse(pattern.exists()); self.assertFalse(bad.exists())
        self.assertEqual(score.read_bytes(), b'valid ROC_AUC')
        self.assertTrue(mixed.exists()); self.assertTrue(keep.exists())
        self.assertTrue((self.root/'data/clean_discrete/sub1').is_dir())

    def test_cleanup_rejects_broad_manifest_path_before_deletion(self):
        run = self.prepare()
        path = run/'plan.json'; plan = json.loads(path.read_text())
        plan['cleanup_paths'].append('results')
        path.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, 'cleanup|allowlist'):
            self.driver.clean_old(run)

    def test_submission_records_array_dependency_and_no_duplicate_jobs(self):
        run = self.prepare(); self.driver.clean_old(run)
        completed = [subprocess.CompletedProcess([], 0, '1234\n', ''),
                     subprocess.CompletedProcess([], 0, '1235;cluster\n', '')]
        with patch.object(self.driver.subprocess, 'run', side_effect=completed) as call:
            self.driver.submit(run)
        self.assertEqual(call.call_count, 2)
        self.assertIn('--array=0-9%4', call.call_args_list[0].args[0])
        self.assertIn('--dependency=afterok:1234', call.call_args_list[1].args[0])
        self.assertEqual(json.loads((run/'submission.json').read_text())['group_job'], '1235')
        with self.assertRaisesRegex(ValueError, 'already submitted'):
            self.driver.submit(run)

    def test_launcher_has_login_shell_and_valid_bash_syntax(self):
        run = self.prepare()
        shell = run/'run_tasks.sh'
        self.assertTrue(shell.read_text().startswith('#!/bin/bash -l\n'))
        bash = Path('D:/Git/bin/bash.exe')
        result = subprocess.run([str(bash), '-n', str(shell)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_real_task_exit_code_and_completion_markers(self):
        script = self.root/'scripts/py/3.decoding_discrete'/NAMES[2]
        script.write_text('raise SystemExit(7)\n', encoding='utf-8')
        run = self.prepare()
        (run/'single_0.done').write_text('old successful attempt\n')
        self.assertEqual(self.driver.run_task(run, 'single', 0), 7)
        self.assertFalse((run/'single_0.done').exists())
        self.assertEqual(self.driver.run_task(run, 'single', 2), 0)
        self.assertTrue((run/'single_2.done').is_file())

    def test_source_changes_prevent_cleanup_or_submission(self):
        run = self.prepare()
        script = self.root/'scripts/py/3.decoding_discrete'/NAMES[2]
        script.write_text('# changed scientific version\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Sources changed'):
            self.driver.clean_old(run)

    def test_clean_cohort_changes_invalidate_prepared_run(self):
        run = self.prepare()
        (self.root/'data/clean_discrete/sub9').mkdir()
        with self.assertRaisesRegex(ValueError, 'Clean cohort changed'):
            self.driver.clean_old(run)

    def test_historical_auc_subject_without_clean_data_is_rejected_before_cleanup(self):
        folder = self.root/'results/decoding_idsess_discrete/sub99'
        folder.mkdir(parents=True)
        score = folder/'sub99_s1_w1_sliding_scores_discrete.npz'
        score.write_bytes(b'preserved historical ROC_AUC')
        with self.assertRaisesRegex(ValueError, 'sub99.*clean|clean.*sub99'):
            self.prepare()
        self.assertEqual(score.read_bytes(), b'preserved historical ROC_AUC')

    def test_existing_channel_outputs_get_a_third_dependent_stage_and_narrow_cleanup(self):
        old = self.root/'results/decoding_channel_attribution_discrete/s1_w1_sliding/old.npz'
        old.parent.mkdir(parents=True); old.write_bytes(b'old signed channel patterns')
        keep = self.root/'results/decoding_channel_attribution_discrete/s1_acc1_sliding/keep.npz'
        keep.parent.mkdir(); keep.write_bytes(b'unchanged accuracy channels')
        run = self.prepare(); plan = json.loads((run/'plan.json').read_text())
        self.assertEqual(len(plan['channel_tasks']), 1)
        command = self.driver.commands(plan, plan['channel_tasks'][0])[0]
        self.assertIn('--channel-analysis', command)
        self.assertEqual(command[command.index('--stage')+1], 'all')
        self.driver.clean_old(run)
        self.assertFalse(old.exists()); self.assertTrue(keep.exists())
        completed = [subprocess.CompletedProcess([], 0, str(i)+'\n', '') for i in (11, 12, 13)]
        with patch.object(self.driver.subprocess, 'run', side_effect=completed) as call:
            self.driver.submit(run)
        self.assertIn('--dependency=afterok:12', call.call_args_list[2].args[0])

    def test_symlink_target_is_rejected_before_any_other_deletion(self):
        safe = self.root/'results/confidence_conditioned_auc_discrete'
        safe.mkdir(parents=True); (safe/'keep-until-check-completes').write_text('keep')
        other = self.root/'elsewhere'; other.mkdir()
        alias = self.root/'results/group_confidence_conditioned_auc_ttest_discrete'
        try:
            alias.symlink_to(other, target_is_directory=True)
        except OSError as error:
            self.skipTest('OS does not permit directory symlinks: '+str(error))
        run = self.prepare()
        with self.assertRaisesRegex(ValueError, 'symlink'):
            self.driver.clean_old(run)
        self.assertTrue((safe/'keep-until-check-completes').is_file())


if __name__ == '__main__':
    unittest.main()
