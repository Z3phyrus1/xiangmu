"""Current numbered workflows must mean cross-lock, never same-lock."""
import contextlib
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import analysis_layout as layout

EXPECTED = {'all':('standard',9), 'session_compare':('session_compare',18),
            'confidence_conditioned':('confidence_conditioned',12),
            'confidence_distance':('confidence_distance',12), 'gateabs2':('gateabs2',9),
            'confidence_by_difficulty':('confidence_by_difficulty',27)}


def load(path):
    spec=importlib.util.spec_from_file_location('cross_entry_'+path.stem.replace('.','_'),path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CrossEntryTests(unittest.TestCase):
    def test_obsolete_cli_and_jobs_modules_are_absent_from_source(self):
        for name in ('cross_generalization_cli.py', 'cross_generalization_jobs.py'):
            self.assertFalse((ROOT/name).exists(), 'Duplicate helper remains: ' + name)

    def test_numbered_subjects_dispatch_through_existing_temporal_cli(self):
        import temporal_cli
        self.assertTrue(callable(getattr(temporal_cli, 'cross_main', None)),
                        'Cross-lock CLI should be integrated into temporal_cli.cross_main')
        for profile, (family, _) in EXPECTED.items():
            module = load(ROOT/layout.PROFILES[profile]['generalization_subject'])
            with patch.object(temporal_cli, 'cross_main', return_value=0) as run:
                self.assertEqual(module.main(['--list-conditions']), 0)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.kwargs['default_families'], [family])
            self.assertEqual(tuple(run.call_args.kwargs['allowed_families']), (family,))

    def test_numbered_generators_use_existing_temporal_jobs_cross_functions(self):
        import temporal_jobs
        self.assertTrue(callable(getattr(temporal_jobs, 'cross_dependencies_for', None)))
        self.assertTrue(callable(getattr(temporal_jobs, 'generate_cross_subject_bundle', None)))
        for profile, (family, _) in EXPECTED.items():
            module = load(ROOT/layout.PROFILES[profile]['generalization_generator'])
            with patch.object(temporal_jobs, 'generate_cross_subject_bundle', return_value=ROOT/'dummy') as run:
                self.assertEqual(module.generate_subject_bundle(['sub79']), ROOT/'dummy')
            self.assertEqual(run.call_args.kwargs['profile'], profile)
            self.assertEqual(run.call_args.args[0], ['sub79'])
            self.assertEqual(run.call_args.args[2], [family])

    def test_all_numbered_subjects_list_only_three_forward_pairs(self):
        for profile,(family,count) in EXPECTED.items():
            with self.subTest(profile=profile):
                module=load(ROOT/layout.PROFILES[profile]['generalization_subject'])
                output=io.StringIO()
                with contextlib.redirect_stdout(output):
                    self.assertEqual(module.main(['--list-conditions']),0)
                rows=[line.split('\t') for line in output.getvalue().splitlines() if line.strip()]
                self.assertEqual(len(rows),count)
                self.assertEqual({row[0] for row in rows},{family})
                self.assertTrue(all('_to_' in row[1] for row in rows))
                self.assertEqual({row[1].split('_to_')[0] for row in rows},{'s1','r1'})
                self.assertTrue(all(any(pair in row[1] for pair in
                                    ('s1_to_r1_','s1_to_s2_','r1_to_s2_')) for row in rows))

    def test_real_group_entry_dispatches_only_its_cross_lock_family(self):
        import cross_generalization_group as group
        for profile,(family,_) in EXPECTED.items():
            module=load(ROOT/layout.PROFILES[profile]['generalization_group'])
            with patch.object(group,'run_group',return_value=dict(summary=[],exit_code=0)) as run:
                self.assertEqual(module.main([]),0)
            self.assertEqual(run.call_args.kwargs['families'],[family])

    def test_generators_have_new_tag_and_copy_cross_lock_dependencies(self):
        with tempfile.TemporaryDirectory() as temporary:
            for profile,(family,count) in EXPECTED.items():
                module=load(ROOT/layout.PROFILES[profile]['generalization_generator'])
                self.assertEqual(module.run_tag,'crosslocks1')
                output=module.generate_subject_bundle(['sub79'],Path(temporary)/profile)
                tasks=list(output.glob('decode_*.py'))
                self.assertEqual(len(tasks),1)
                for name in ('cross_generalization_inputs.py','cross_generalization.py',
                             'temporal_cli.py','temporal_jobs.py','temporal_inputs.py'):
                    self.assertTrue((output/name).is_file(),name)
                for name in ('cross_generalization_cli.py','cross_generalization_jobs.py'):
                    self.assertFalse((output/name).exists(),name)
                    self.assertNotIn(name[:-3], tasks[0].read_text(encoding='utf-8'))
                generated=load(tasks[0])
                capture=io.StringIO()
                with contextlib.redirect_stdout(capture):
                    self.assertEqual(generated.main(['--list-conditions']),0)
                self.assertEqual(len(capture.getvalue().splitlines()),count)
                self.assertNotIn('sbatch',(output/'run_all_ssh.sh').read_text(encoding='utf-8'))
                # A fresh interpreter can only use the files copied into this
                # bundle; parent-process imports must not mask a dependency.
                standalone = subprocess.run([sys.executable, '-X', 'utf8', tasks[0].name, '--list-conditions'],
                                            cwd=str(output), capture_output=True, text=True, timeout=60)
                self.assertEqual(standalone.returncode, 0, standalone.stderr)
                rows = [line.split('\t') for line in standalone.stdout.splitlines() if line.strip()]
                self.assertEqual(len(rows), count)
                self.assertEqual({row[0] for row in rows}, {family})

    def test_selection_of_reverse_or_same_lock_never_silently_runs(self):
        module=load(ROOT/layout.PROFILES['all']['generalization_subject'])
        for options in (['--train-lock','r1','--test-lock','s1'],
                        ['--train-lock','s1','--test-lock','s1']):
            with self.subTest(options=options), self.assertRaises(ValueError):
                module.main(options+['--list-conditions'])


if __name__=='__main__':
    unittest.main()
