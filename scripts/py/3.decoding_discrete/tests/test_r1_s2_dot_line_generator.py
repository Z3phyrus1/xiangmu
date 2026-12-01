"""Standalone discrete R1/S2 generator contracts, without EEG processing."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[4]
FOLDER = REPO / 'scripts/py/3.decoding_discrete'
ENTRY = FOLDER / '48.1.generate_jobs_r1_s2_dot_line.py'
BASH = Path('D:/Git/bin/bash.exe') if os.name == 'nt' else Path('/bin/bash')
DEPENDENCIES = ('38.0.single_subject_dot_line_cross_decoding.py',
                'common_settings.py', 'utils.py', 'eeg_baseline.py')
TEMPLATE = '''from pathlib import Path
CATEGORY = 'discrete'
sub = 'sub18'
n_jobs = 4
n_splits = 100
test_size = .2
random_state = 12345
c_value = 1.
max_iter = 3000
PROJECT_ROOT = Path('/original/root')
'''


def posix(path):
    value = Path(path).resolve().as_posix()
    return '/' + value[0].lower() + value[2:] if os.name == 'nt' else value


def assignments(path):
    namespace = {'Path': Path}
    selected = {'CATEGORY', 'sub', 'n_jobs', 'n_splits', 'test_size',
                'random_state', 'c_value', 'max_iter', 'PROJECT_ROOT'}
    nodes = [node for node in ast.parse(path.read_text(encoding='utf-8')).body
             if isinstance(node, ast.Assign) and len(node.targets) == 1
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id in selected]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


class R1S2DotLineGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(ENTRY.is_file(), 'Missing standalone R1/S2 dot-line generator')
        spec = importlib.util.spec_from_file_location('r1_s2_generator_under_test', ENTRY)
        self.generator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.generator)
        temporary = tempfile.TemporaryDirectory(prefix='r1 s2 generator ')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.sources = self.root / 'source'
        self.sources.mkdir()
        self.template = self.sources / '48.0.single_subject_r1_s2_dot_line.py'
        self.template.write_text(TEMPLATE, encoding='utf-8')
        self.dependencies = []
        for index, name in enumerate(DEPENDENCIES):
            path = self.sources / name
            with path.open('w', encoding='utf-8', newline='\n') as stream:
                stream.write('# dependency snapshot %d\n' % index)
            self.dependencies.append(path)
        self.generator.template = self.template
        self.generator.dependencies = tuple(self.dependencies)
        self.generator.PROJECT_ROOT = self.root
        self.output = self.root / 'output bundle'

    def eeg(self, subject, *locks):
        folder = self.root / 'data/clean_discrete' / subject
        folder.mkdir(parents=True, exist_ok=True)
        for lock in locks:
            filename = 'clean_epochs_%s_ICA_%s_sess1-epo.fif' % (lock, subject)
            (folder / filename).touch()
        return folder

    def test_auto_requires_actual_fif_for_both_locks_and_numerically_sorts(self):
        self.eeg('sub18', 'response1', 'task2')
        self.eeg('sub2', 'response1', 'task2')
        self.eeg('sub3')
        self.eeg('sub4', 'response1')
        self.eeg('sub5', 'task2')
        # Matching directories and unclean FIFs are not real clean EEG files.
        bad = self.eeg('sub6', 'response1')
        (bad / 'clean_epochs_task2_ICA_fake.fif').mkdir()
        (bad / 'epochs_task2.fif').touch()
        found = self.generator.discover_subjects(self.root / 'data/clean_discrete')
        self.assertEqual(found, ['sub2', 'sub18'])
        with self.assertRaises(FileNotFoundError):
            self.generator.discover_subjects(self.root / 'data/clean_discrete', ['sub4'])
        with self.assertRaises(ValueError):
            self.generator.discover_subjects(self.root / 'data/clean_discrete', ['sub2', 'sub2'])

    def test_one_customized_pair_per_subject_with_dependencies_and_manifest(self):
        self.generator.n_jobs = 2
        self.generator.n_splits = 3
        self.generator.test_size = .25
        self.generator.random_state = 17
        self.generator.c_value = .5
        self.generator.max_iter = 40
        output = self.generator.generate_subject_bundle(['sub18', 'sub2'], self.output)
        self.assertEqual(output, self.output)
        self.assertEqual(json.loads((output / 'subjects.json').read_text()), ['sub2', 'sub18'])
        jobs = (output / 'jobs.txt').read_text().splitlines()
        self.assertEqual(jobs, ['proc_sub2_r1_to_s2_w1_dot_line_discrete.sh',
                                'proc_sub18_r1_to_s2_w1_dot_line_discrete.sh'])
        self.assertEqual(len(list(output.glob('decode_*.py'))), 2)
        self.assertEqual(len(list(output.glob('proc_*.sh'))), 2)
        for subject in ('sub2', 'sub18'):
            script = output / ('decode_%s_r1_to_s2_w1_dot_line_discrete.py' % subject)
            values = assignments(script)
            expected = {'sub': subject, 'n_jobs': 2, 'n_splits': 3, 'test_size': .25,
                        'random_state': 17, 'c_value': .5, 'max_iter': 40,
                        'CATEGORY': 'discrete', 'PROJECT_ROOT': self.root}
            for key, value in expected.items():
                self.assertEqual(values[key], value)
        for dependency in self.dependencies:
            self.assertEqual((output / dependency.name).read_bytes(), dependency.read_bytes())
        for path in output.iterdir():
            if path.is_file():
                self.assertNotIn(b'\r', path.read_bytes(), path.name)
        self.assertTrue((output / 'outputs').is_dir())

    def test_existing_output_and_bad_configuration_leave_files_untouched(self):
        for name, value in [('n_jobs', 0), ('n_splits', True), ('test_size', 1.),
                            ('random_state', 2**32), ('c_value', float('nan')),
                            ('max_iter', -1), ('account', 'bad account'),
                            ('wall_time', '10:99:00'), ('run_tag', '../unsafe')]:
            before = getattr(self.generator, name)
            setattr(self.generator, name, value)
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    self.generator.generate_subject_bundle(['sub18'], self.output)
                self.assertFalse(self.output.exists())
            setattr(self.generator, name, before)
        with self.assertRaises(ValueError):
            self.generator.generate_subject_bundle(['sub18', 'sub18'], self.output)
        self.output.mkdir()
        sentinel = self.output / 'keep.txt'
        sentinel.write_text('preserve', encoding='utf-8')
        with self.assertRaisesRegex(FileExistsError, 'run_tag'):
            self.generator.generate_subject_bundle(['sub18'], self.output)
        self.assertEqual(sentinel.read_text(), 'preserve')

    def test_missing_dependency_or_template_setting_creates_no_partial_bundle(self):
        self.dependencies[-1].unlink()
        with self.assertRaises(FileNotFoundError):
            self.generator.generate_subject_bundle(['sub18'], self.output)
        self.assertFalse(self.output.exists())
        self.dependencies[-1].write_text('# restored\n', encoding='utf-8')
        self.template.write_text(TEMPLATE.replace('sub = \'sub18\'\n', ''), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'sub'):
            self.generator.generate_subject_bundle(['sub18'], self.output)
        self.assertFalse(self.output.exists())
        self.template.write_text(TEMPLATE.replace("'discrete'", "'nondiscrete'"), encoding='utf-8')
        with self.assertRaises(ValueError):
            self.generator.generate_subject_bundle(['sub18'], self.output)

    @unittest.skipUnless(BASH.is_file(), 'Bash required')
    def test_generated_shell_syntax_and_direct_execution_survive_unset_slurm_and_conda(self):
        activation = self.root / 'conda setup.sh'
        with activation.open('w', encoding='utf-8', newline='\n') as stream:
            # Real conda activation can access unset variables, so nounset must wait.
            stream.write('unused="$GENERATOR_TEST_UNSET"\nconda() { return 0; }\n')
        self.generator.conda_setup = posix(activation)
        output = self.generator.generate_subject_bundle(['sub18'], self.output)
        python = output / 'decode_sub18_r1_to_s2_w1_dot_line_discrete.py'
        python.write_text('from pathlib import Path\nPath("ran.txt").write_text("ok")\n', encoding='utf-8')
        bin_dir = self.root / 'bin'
        bin_dir.mkdir()
        with (bin_dir / 'python3').open('w', encoding='utf-8', newline='\n') as stream:
            stream.write('#!/bin/bash\nexec ' + __import__('shlex').quote(posix(sys.executable)) + ' "$@"\n')
        (bin_dir / 'python3').chmod(0o755)
        for path in output.glob('*.sh'):
            self.assertTrue(path.read_bytes().startswith(b'#!/bin/bash -l\n'))
            result = subprocess.run([str(BASH), '-n', str(path)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        env = dict(os.environ)
        env.pop('SLURM_JOB_ID', None)
        env.pop('GENERATOR_TEST_UNSET', None)
        env['PATH'] = posix(bin_dir) + ':' + env.get('PATH', '')
        result = subprocess.run([str(BASH), str(output / 'proc_sub18_r1_to_s2_w1_dot_line_discrete.sh')],
                                cwd=str(self.root), env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual((output / 'ran.txt').read_text(), 'ok')
        # A scheduler spool copy must use the saved bundle directory instead.
        (output / 'ran.txt').unlink()
        spool = self.root / 'slurm_spool.sh'
        spool.write_bytes((output / 'proc_sub18_r1_to_s2_w1_dot_line_discrete.sh').read_bytes())
        env['SLURM_JOB_ID'] = '123'
        result = subprocess.run([str(BASH), str(spool)], cwd=str(self.root), env=env,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual((output / 'ran.txt').read_text(), 'ok')

    @unittest.skipUnless((FOLDER / '48.0.single_subject_r1_s2_dot_line.py').is_file(),
                         'Core decoder not yet available')
    def test_real_cli_bundle_and_copied_decoder_help(self):
        self.eeg('sub18', 'response1', 'task2')
        result = subprocess.run([sys.executable, str(ENTRY), '--subjects', 'auto',
            '--project-root', str(self.root), '--output-dir', str(self.output),
            '--n-splits', '2', '--n-jobs', '1', '--test-size', '.3',
            '--random-state', '19', '--c-value', '.75', '--max-iter', '25'],
            capture_output=True, text=True, encoding='utf-8', timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        copied = self.output / 'decode_sub18_r1_to_s2_w1_dot_line_discrete.py'
        self.assertEqual(assignments(copied)['PROJECT_ROOT'], self.root)
        for name in DEPENDENCIES:
            self.assertEqual((self.output / name).read_text(encoding='utf-8'),
                             (FOLDER / name).read_text(encoding='utf-8-sig'))
        help_result = subprocess.run([sys.executable, str(copied), '--help'],
            capture_output=True, text=True, encoding='utf-8', timeout=60)
        self.assertEqual(help_result.returncode, 0, help_result.stdout + help_result.stderr)
        self.assertIn('--subject', help_result.stdout)
        self.assertIn('--project-root', help_result.stdout)


if __name__ == '__main__':
    unittest.main()
