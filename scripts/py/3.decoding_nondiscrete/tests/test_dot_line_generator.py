"""Standalone bundle generation without touching project EEG or server jobs."""
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
VARIABLES = dict(sub='sub18', load_data='s1', decode_type='acc1',
                 direction='dot_to_line', decode_method='sliding', n_jobs=4,
                 n_splits=100, test_size=.2, random_state=12345,
                 c_value=1., max_iter=3000)


def load_generator():
    path = ROOT / '38.1.generate_jobs_dot_line_cross_decoding.py'
    spec = importlib.util.spec_from_file_location('dot_line_generator_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DotLineGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.g = load_generator()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.template = self.root / 'template.py'
        # The fixture actually executes its defaults; no CLI can conceal a wrong
        # replacement. The real template is checked separately when available.
        self.source = '\n'.join(f'{k} = {v!r}' for k, v in VARIABLES.items())
        self.source += "\nCATEGORY = 'nondiscrete'\n"
        self.source += '\nimport json\nprint(json.dumps({' + ','.join(
            f'{k!r}: {k}' for k in VARIABLES) + '}))\n'
        self.template.write_text(self.source, encoding='utf-8')
        self.deps = []
        for name in ('common_settings.py', 'utils.py', 'eeg_baseline.py'):
            path = self.root / name
            path.write_text('# fixture dependency\n', encoding='utf-8')
            self.deps.append(path)
        self.g.template = self.template
        self.g.dependencies = tuple(self.deps)

    def test_default_matrix_executes_customized_defaults_and_copies_dependencies(self):
        output = self.g.generate_subject_bundle(['sub81'], self.root / 'jobs')
        scripts = sorted(output.glob('decode_*.py'))
        self.assertEqual(len(scripts), 12)
        self.assertEqual(len(list(output.glob('proc_*.sh'))), 12)
        self.assertTrue((output / 'outputs').is_dir())
        combinations = set()
        for path in scripts:
            result = subprocess.run([sys.executable, str(path)], check=True,
                                    capture_output=True, text=True)
            values = json.loads(result.stdout)
            self.assertEqual(values['sub'], 'sub81')
            self.assertEqual(values['n_splits'], 100)
            self.assertEqual(values['test_size'], .2)
            self.assertEqual(values['c_value'], 1.)
            self.assertEqual(values['decode_method'], 'sliding')
            combinations.add((values['load_data'], values['decode_type'], values['direction']))
            key = f"sub81_{values['load_data']}_{values['decode_type']}_{values['direction']}_nondiscrete"
            self.assertEqual(path.name, f'decode_{key}.py')
            shell = output / f'proc_{key}.sh'
            self.assertTrue(shell.is_file())
            self.assertNotIn(b'\r\n', shell.read_bytes())
            self.assertNotIn(b'\r\n', path.read_bytes())
        self.assertEqual(combinations, {(lock, target, direction)
                         for lock in ('s1', 's2')
                         for target in ('acc1', 'acc2', 'w1')
                         for direction in ('dot_to_line', 'line_to_dot')})
        for dep in self.deps:
            self.assertEqual((output / dep.name).read_bytes(), dep.read_bytes())

    def test_rejects_invalid_configuration_before_creating_directory(self):
        invalid = [('n_jobs', -1), ('n_splits', 0), ('n_splits', True),
                   ('test_size', 1.), ('test_size', float('nan')),
                   ('c_value', 0), ('c_value', float('inf')), ('max_iter', 0),
                   ('random_state', -1), ('decode_method', 'generalization'),
                   ('load_data', ('s1', 's1')), ('decode_type', 'acc'),
                   ('direction', 'dot_to_dot'), ('account', 'name\nmalformed'),
                   ('conda_env', 'decoding_env')]
        for key, value in invalid:
            with self.subTest(key=key, value=value), patch.object(self.g, key, value):
                target = self.root / 'invalid_jobs'
                with self.assertRaises((ValueError, TypeError)):
                    self.g.generate_subject_bundle(['sub81'], target)
                self.assertFalse(target.exists())

    def test_rejects_bad_template_before_creating_directory(self):
        for source in (self.source.replace("direction = 'dot_to_line'", ''),
                       self.source + "\nsub = 'sub99'\n"):
            with self.subTest(source=source):
                self.template.write_text(source, encoding='utf-8')
                target = self.root / 'bad_template'
                with self.assertRaises(ValueError):
                    self.g.generate_subject_bundle(['sub81'], target)
                self.assertFalse(target.exists())

    def test_rejects_existing_output_without_modifying_it(self):
        target = self.root / 'existing'
        target.mkdir()
        sentinel = target / 'keep.txt'
        sentinel.write_text('user content', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            self.g.generate_subject_bundle(['sub81'], target)
        self.assertEqual(sentinel.read_text(encoding='utf-8'), 'user content')
        self.assertEqual(list(target.iterdir()), [sentinel])

    def test_rejects_wrong_template_category(self):
        self.template.write_text(self.source.replace("CATEGORY = 'nondiscrete'", "CATEGORY = 'wrong'"), encoding='utf-8')
        output = self.root / 'wrong_category'
        with self.assertRaisesRegex(ValueError, 'category'):
            self.g.generate_subject_bundle(['sub81'], output)
        self.assertFalse(output.exists())

    def test_ssh_batch_continues_failures_and_writes_per_job_logs(self):
        bash = shutil.which('bash')
        if bash is None and Path('D:/Git/bin/bash.exe').is_file():
            bash = 'D:/Git/bin/bash.exe'
        if bash is None:
            self.skipTest('bash is unavailable')
        output = self.g.generate_subject_bundle(['sub81'], self.root / 'batch')
        for path in output.glob('proc_*.sh'):
            path.unlink()
        (output / 'proc_sub01_nondiscrete.sh').write_text('#!/bin/bash\necho first-fails\nexit 1\n', encoding='utf-8')
        (output / 'proc_sub02_nondiscrete.sh').write_text('#!/bin/bash\necho next-runs\n', encoding='utf-8')
        runner = output / 'run_all_ssh.sh'
        result = subprocess.run([bash, runner.as_posix()], cwd=self.root,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn('DONE proc_sub02_nondiscrete.sh', result.stdout)
        self.assertIn('FAILED proc_sub01_nondiscrete.sh', result.stdout)
        self.assertIn('next-runs', (output / 'ssh_logs/proc_sub02_nondiscrete.log').read_text())

    def test_auto_discovery_ignores_empty_and_non_subject_folders(self):
        for name in ('sub81', 'sub9', 'sub82', 'notes'):
            (self.root / name).mkdir()
        for name in ('sub81', 'sub9', 'notes'):
            (self.root / name / 'clean_epochs_task1_ICA_sample-epo.fif').touch()
        self.assertEqual(self.g.discover_subjects(self.root, 'auto'), ['sub9', 'sub81'])
        with self.assertRaises(FileNotFoundError):
            self.g.discover_subjects(self.root, ['sub82'])
        with self.assertRaises(ValueError):
            self.g.generate_subject_bundle(['sub81', 'sub81'], self.root / 'duplicates')

    def test_all_runtime_variables_are_customized(self):
        changes = dict(load_data='r1', decode_type='acc2', direction='line_to_dot',
                       n_jobs=2, n_splits=3, test_size=.3, random_state=8,
                       c_value=.4, max_iter=500)
        with patch.multiple(self.g, **changes):
            output = self.g.generate_subject_bundle(['sub67'], self.root / 'custom')
        path = next(output.glob('decode_*.py'))
        result = subprocess.run([sys.executable, str(path)], check=True,
                                capture_output=True, text=True)
        values = json.loads(result.stdout)
        for key, value in changes.items():
            self.assertEqual(values[key], value)
        shell = next(output.glob('proc_*.sh')).read_text(encoding='utf-8')
        self.assertTrue(shell.startswith('#!/bin/bash -l\n'))
        self.assertIn('#SBATCH --cpus-per-task=2', shell)
        self.assertIn('/home/ChenQi_13/miniconda3/etc/profile.d/conda.sh', shell)
        self.assertIn('/home/ChenQi_13/miniconda3/envs/decoding_env', shell)
        self.assertIn('SLURM_JOB_ID', shell)
        self.assertIn('BASH_SOURCE', shell)
        self.assertIn(path.name, shell)
        self.assertNotIn('module load', shell)

    def test_direct_bash_run_locates_its_bundle_from_another_directory(self):
        bash = shutil.which('bash')
        if bash is None and Path('D:/Git/bin/bash.exe').is_file():
            bash = 'D:/Git/bin/bash.exe'
        if bash is None:
            self.skipTest('bash is unavailable')
        setup = self.root / 'test_conda.sh'
        # Git Bash accepts /c/... paths for source; Linux uses the normal path.
        setup_posix = setup.as_posix()
        if os.name == 'nt':
            setup_posix = '/' + setup_posix[0].lower() + setup_posix[2:]
        setup.write_text('conda() { [[ "$1" == activate ]]; }\n'
                         'python3() { ' + shlex.quote(Path(sys.executable).as_posix()) +
                         ' "$@"; }\n', encoding='utf-8')
        with patch.multiple(self.g, load_data='s1', decode_type='acc1',
                            direction='dot_to_line', conda_setup=setup_posix):
            output = self.g.generate_subject_bundle(['sub81'], self.root / 'bash_bundle')
        shell = next(output.glob('proc_*.sh'))
        env = os.environ.copy()
        env.pop('SLURM_JOB_ID', None)
        env.pop('SLURM_SUBMIT_DIR', None)
        result = subprocess.run([bash, str(shell).replace('\\', '/')],
                                cwd=self.root, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['sub'], 'sub81')


if __name__ == '__main__':
    unittest.main()
