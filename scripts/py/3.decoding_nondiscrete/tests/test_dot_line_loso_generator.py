"""Standalone LOSO Python/Slurm bundles and their frozen provenance."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

FOLDER = Path(__file__).resolve().parents[1]
CATEGORY = FOLDER.name.replace('3.decoding_', '')


def load():
    spec = importlib.util.spec_from_file_location('loso_generator_' + CATEGORY,
        FOLDER / '44.1.generate_jobs_dot_line_loso.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assignments(path):
    return {node.targets[0].id: node.value for node in ast.parse(path.read_text(encoding='utf-8')).body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}


class LosoGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.m = load()

    def test_four_folds_per_person_and_two_frozen_preparations(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = self.m.generate_subject_bundle(['sub3', 'sub1'], Path(tmp) / 'jobs')
            jobs = (output / 'jobs.txt').read_text(encoding='utf-8').splitlines()
            prepares = (output / 'prepare_jobs.txt').read_text(encoding='utf-8').splitlines()
            self.assertEqual(len(jobs), 8)
            self.assertEqual(len(prepares), 2)
            self.assertEqual(set(jobs + prepares), {p.name for p in output.glob('*.sh')})
            for subject in ('sub1', 'sub3'):
                for lock in ('s1', 's2'):
                    for direction in ('dot_to_line', 'line_to_dot'):
                        key = '{}_{}_w1_{}_{}'.format(subject, lock, direction, CATEGORY)
                        self.assertIn('proc_' + key + '.sh', jobs)
                        values = assignments(output / ('decode_' + key + '.py'))
                        for name, expected in [('sub', subject), ('load_data', lock),
                                               ('decode_type', 'w1'), ('direction', direction),
                                               ('analysis', 'fold'), ('subjects', ['sub1', 'sub3'])]:
                            self.assertEqual(ast.literal_eval(values[name]), expected)
                        self.assertEqual(Path(ast.literal_eval(values['PROJECT_ROOT'].args[0])),
                                         self.m.PROJECT_ROOT.resolve())
                        expected = self.m.PROJECT_ROOT / 'results' / (
                            'decoding_dot_line_loso_inputs_' + CATEGORY) / (lock + '_w1') / 'cohort.json'
                        self.assertEqual(Path(ast.literal_eval(values['cohort_file'])), expected.resolve())
            for lock in ('s1', 's2'):
                key = 'prepare_{}_w1_{}'.format(lock, CATEGORY)
                values = assignments(output / (key + '.py'))
                self.assertEqual(ast.literal_eval(values['analysis']), 'prepare')
                self.assertEqual(ast.literal_eval(values['subjects']), ['sub1', 'sub3'])
                self.assertEqual(ast.literal_eval(values['n_jobs']), 1)
                self.assertIn('proc_' + key + '.sh', prepares)

    def test_manifest_hashes_shell_resources_and_conda_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = self.m.generate_subject_bundle(['sub1', 'sub3'], Path(tmp) / 'jobs')
            manifest = json.loads((output / 'subjects.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['schema'], 'dot-line-loso-jobs-v1')
            self.assertEqual(manifest['category'], CATEGORY)
            self.assertEqual(manifest['subjects'], ['sub1', 'sub3'])
            self.assertEqual(manifest['locks'], ['s1', 's2'])
            self.assertEqual(manifest['targets'], ['w1'])
            self.assertEqual(manifest['directions'], ['dot_to_line', 'line_to_dot'])
            self.assertEqual(manifest['settings'], dict(n_jobs=4, random_state=12345,
                                                       c_value=1., max_iter=3000))
            self.assertEqual(manifest['resources'], dict(cpus=4, mem_gb=32,
                wall_time='100:00:00', account='ChenQi_13'))
            artifacts = {path.name for path in output.iterdir() if path.suffix in ('.py', '.sh')}
            self.assertEqual(set(manifest['artifact_sha256']), artifacts)
            for name, digest in manifest['artifact_sha256'].items():
                self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), digest)
            for dependency in ('utils.py', 'common_settings.py', 'eeg_baseline.py'):
                self.assertEqual((output / dependency).read_bytes(), (FOLDER / dependency).read_bytes())
            self.assertTrue((output / 'outputs').is_dir())
            for shell in output.glob('*.sh'):
                source = shell.read_text(encoding='utf-8')
                self.assertTrue(source.startswith('#!/bin/bash -l\n#SBATCH'))
                cpus = 1 if shell.name.startswith('proc_prepare_') else 4
                self.assertIn('#SBATCH --cpus-per-task=' + str(cpus), source)
                self.assertIn('#SBATCH --mem=32G', source)
                self.assertNotIn('--mem-per-cpu', source)
                self.assertNotIn('SLURM_SUBMIT_DIR', source)
                self.assertNotIn('--subjects', source)
                self.assertNotIn('scripts=(', source)
                self.assertLess(source.index('source '), source.index('set -u'))
                self.assertLess(source.index('conda activate '), source.index('set -u'))

    def test_no_overwrite_and_render_failures_create_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'jobs'
            self.m.generate_subject_bundle(['sub1', 'sub3'], output)
            before = (output / 'subjects.json').read_bytes()
            with self.assertRaises(FileExistsError):
                self.m.generate_subject_bundle(['sub1', 'sub3'], output)
            self.assertEqual((output / 'subjects.json').read_bytes(), before)
            for selection in (['sub1'], ['sub1', 'sub1'], ['sub1', 'notes']):
                target = Path(tmp) / 'bad'
                with self.assertRaises(ValueError):
                    self.m.generate_subject_bundle(selection, target)
                self.assertFalse(target.exists())
            self.m.template = Path(tmp) / 'bad_template.py'
            self.m.template.write_text("CATEGORY = {!r}\nsub = 'sub1'\n".format(CATEGORY), encoding='utf-8')
            with self.assertRaises(ValueError):
                self.m.generate_subject_bundle(['sub1', 'sub3'], Path(tmp) / 'broken')
            self.assertFalse((Path(tmp) / 'broken').exists())

    def test_discovery_and_configuration_are_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for subject in ('sub10', 'sub2', 'sub999', 'notes'):
                (root / subject).mkdir()
            for subject in ('sub10', 'sub2', 'notes'):
                (root / subject / 'clean_epochs_task1_ICA_a.fif').touch()
            self.assertEqual(self.m.discover_subjects(root), ['sub2', 'sub10'])
            with self.assertRaises(FileNotFoundError):
                self.m.discover_subjects(root, ['sub2', 'sub999'])
        for key, value in [('load_data', ('r1',)), ('decode_type', ('acc1',)),
                           ('direction', ('dot',)), ('n_jobs', True), ('mem_gb', 0),
                           ('conda_env', 'decoding_env'), ('c_value', float('nan'))]:
            module = load()
            setattr(module, key, value)
            with self.subTest(key=key), self.assertRaises(ValueError):
                module._validate_configuration()

    def test_generated_shells_parse_and_categories_have_same_source(self):
        other = FOLDER.parent / ('3.decoding_' + ('nondiscrete' if CATEGORY == 'discrete' else 'discrete'))
        name = '44.1.generate_jobs_dot_line_loso.py'
        left = (FOLDER / name).read_text(encoding='utf-8')
        right = (other / name).read_text(encoding='utf-8')
        self.assertEqual(left.replace("CATEGORY = '" + CATEGORY + "'", "CATEGORY = 'CATEGORY'"),
                         right.replace("CATEGORY = '" + ('nondiscrete' if CATEGORY == 'discrete' else 'discrete') + "'",
                                       "CATEGORY = 'CATEGORY'"))
        bash = Path('D:/Git/bin/bash.exe')
        if not bash.is_file():
            self.skipTest('Git Bash unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            output = self.m.generate_subject_bundle(['sub1', 'sub3'], Path(tmp) / 'jobs')
            for shell in output.glob('*.sh'):
                result = subprocess.run([str(bash), '-n', str(shell)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
