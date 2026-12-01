"""生成器回归测试；只使用临时文件，不执行 EEG 预处理或提交 Slurm。"""
import ast
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / '2.1.generate_preprocessing_aftersoto.py'


class PreprocessingGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(GENERATOR.is_file(), '缺少预处理生成器')
        spec = importlib.util.spec_from_file_location('preprocessing_generator', GENERATOR)
        self.gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.gen)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def recording(self, subject):
        folder = self.root / 'eeg' / subject / 'recording1'
        folder.mkdir(parents=True)
        (folder / 'example_sess1.vhdr').touch()

    def test_default_bundle_is_inside_preprocessing_folder(self):
        self.assertEqual(self.gen.scripts_folder, ROOT / 'bash_preprocessing_aftersoto_run1')

    def test_nested_generated_main_resolves_project_paths_from_file(self):
        project = self.root / 'xiangmu'
        target = project / 'scripts' / 'py' / '1.preprocessing' / 'jobs'
        self.gen.generate_subject_bundle(['sub18'], target)
        source = (target / 'preprocess_sub18.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        main_block = next(node for node in tree.body if isinstance(node, ast.If)
                          and isinstance(node.test, ast.Compare)
                          and isinstance(node.test.left, ast.Name)
                          and node.test.left.id == '__name__')
        # Execute the real main's path assignments only: no mkdir, EEG or ICA.
        statements = [node for node in main_block.body if isinstance(node, ast.Assign)
                      and isinstance(node.targets[0], ast.Name)
                      and node.targets[0].id in ('working_dir', 'results_dir', 'figures_dir')]
        namespace = {'os': os, 'HERE': target, 'subject': 'sub18'}
        exec(compile(ast.Module(body=statements, type_ignores=[]), '<generated paths>', 'exec'), namespace)
        self.assertEqual(Path(namespace['working_dir']), project / 'data' / 'eeg' / 'sub18')
        self.assertEqual(Path(namespace['results_dir']), project / 'data' / 'clean_EEG' / 'sub18')
        self.assertEqual(Path(namespace['figures_dir']), project / 'figures' / 'preprocessing_dual' / 'sub18')

    def test_auto_scans_raw_recordings_and_sorts_subject_numbers(self):
        for subject in ('sub10', 'sub2', 'not_a_subject'):
            self.recording(subject)
        (self.root / 'eeg' / 'sub3').mkdir()
        self.assertEqual(self.gen.discover_subjects(self.root / 'eeg', 'auto'),
                         ['sub2', 'sub10'])

    def test_explicit_subject_requires_raw_recording(self):
        self.recording('sub18')
        self.assertEqual(self.gen.discover_subjects(self.root / 'eeg', 'sub18'), ['sub18'])
        with self.assertRaises(FileNotFoundError):
            self.gen.discover_subjects(self.root / 'eeg', ['sub19'])

    def test_invalid_or_duplicate_subjects_do_not_create_output(self):
        for subjects in ([], ['sub18', 'sub18'], ['../sub18'], ['sub18;exit'], [18]):
            with self.subTest(subjects=subjects):
                target = self.root / 'jobs'
                with self.assertRaises(ValueError):
                    self.gen.generate_subject_bundle(subjects, target)
                self.assertFalse(target.exists())

    def test_missing_dependency_does_not_create_output(self):
        self.gen.dependencies = (self.root / 'missing.py',)
        with self.assertRaises(FileNotFoundError):
            self.gen.generate_subject_bundle(['sub18'], self.root / 'jobs')
        self.assertFalse((self.root / 'jobs').exists())

    def test_bad_template_does_not_create_output(self):
        for source in ("print('no subject')\n", "subject='a'\nsubject='b'\n", "subject='a'\ndef bad(:\n"):
            with self.subTest(source=source):
                self.gen.template = self.root / 'bad.py'
                self.gen.template.write_text(source, encoding='utf-8')
                with self.assertRaises((ValueError, SyntaxError)):
                    self.gen.generate_subject_bundle(['sub18'], self.root / 'jobs')
                self.assertFalse((self.root / 'jobs').exists())

    def test_existing_bundle_is_never_overwritten(self):
        target = self.root / 'jobs'
        target.mkdir()
        sentinel = target / 'keep.txt'
        sentinel.write_text('keep', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            self.gen.generate_subject_bundle(['sub18'], target)
        self.assertEqual(sentinel.read_text(), 'keep')
        self.assertEqual(list(target.iterdir()), [sentinel])

    def test_cpu_request_must_be_positive_integer(self):
        for value in (0, -1, True, 1.5):
            self.gen.n_jobs = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.gen.generate_subject_bundle(['sub18'], self.root / 'jobs')
        self.assertFalse((self.root / 'jobs').exists())

    def test_bundle_customizes_only_subject_and_local_import_priority(self):
        originals = {path: path.read_bytes() for path in (self.gen.template, *self.gen.dependencies)}
        target = self.gen.generate_subject_bundle(['sub18', 'sub25'], self.root / 'jobs')
        self.assertEqual({path.name for path in target.iterdir()}, {
            'outputs', 'common_settings.py', 'utils.py', 'eeg_baseline.py',
            'preprocess_sub18.py', 'proc_sub18.sh', 'preprocess_sub25.py', 'proc_sub25.sh',
        })
        source_tree = ast.parse(self.gen.template.read_text(encoding='utf-8-sig'))
        original_function = next(node for node in source_tree.body
                                 if isinstance(node, ast.FunctionDef) and node.name == 'process_recording')
        for subject in ('sub18', 'sub25'):
            path = target / f'preprocess_{subject}.py'
            source = path.read_text(encoding='utf-8')
            tree = ast.parse(source)
            assignments = {node.targets[0].id: ast.literal_eval(node.value)
                           for node in tree.body if isinstance(node, ast.Assign)
                           and isinstance(node.targets[0], ast.Name)
                           and node.targets[0].id in ('subject', 'RUN_AUTOREJECT')}
            self.assertEqual(assignments, {'subject': subject, 'RUN_AUTOREJECT': False})
            function = next(node for node in tree.body
                            if isinstance(node, ast.FunctionDef) and node.name == 'process_recording')
            self.assertEqual(ast.dump(function), ast.dump(original_function))
            compile(source, str(path), 'exec')
        for dependency in self.gen.dependencies:
            self.assertEqual((target / dependency.name).read_bytes(), originals[dependency])
        for path, content in originals.items():
            self.assertEqual(path.read_bytes(), content)

    def test_shell_resource_paths_and_syntax(self):
        self.gen.n_jobs = 3
        target = self.gen.generate_subject_bundle(['sub18'], self.root / 'jobs')
        shell_path = target / 'proc_sub18.sh'
        content = shell_path.read_bytes()
        self.assertNotIn(b'\r', content)
        shell = content.decode('utf-8')
        self.assertTrue(shell.startswith('#!/bin/bash -l\n'))
        self.assertIn('#SBATCH --cpus-per-task=3\n', shell)
        self.assertIn('#SBATCH --output=outputs/out_sub18_%j.txt\n', shell)
        self.assertIn('#SBATCH --error=outputs/err_sub18_%j.txt\n', shell)
        self.assertIn('conda activate /home/ChenQi_13/miniconda3/envs/decoding_env', shell)
        self.assertIn('python3 -u preprocess_sub18.py', shell)
        self.assertNotIn('module ', shell)
        bash = 'D:/Git/bin/bash.exe' if Path('D:/Git/bin/bash.exe').exists() else shutil.which('bash')
        if bash:
            result = subprocess.run([bash, '-n'], input=shell, text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_generated_copy_imports_bundled_dependencies_not_parent(self):
        # Import the actual generated code without entering its main block.
        # A parent utils/settings file must not shadow the preprocessing versions.
        for name in ('utils.py', 'common_settings.py', 'eeg_baseline.py'):
            (self.root / name).write_text("raise RuntimeError('wrong parent dependency')\n", encoding='utf-8')
        target = self.gen.generate_subject_bundle(['sub18'], self.root / 'jobs')
        probe = (
            "import runpy,sys; from pathlib import Path; "
            "p=Path(sys.argv[1]).resolve(); d=runpy.run_path(str(p)); "
            "assert d['subject']=='sub18'; "
            "assert Path(d['CS'].__file__).resolve().parent==p.parent; "
            "assert Path(d['utils'].__file__).resolve().parent==p.parent; "
            "assert Path(sys.modules['eeg_baseline'].__file__).resolve().parent==p.parent"
        )
        result = subprocess.run([sys.executable, '-c', probe, str(target / 'preprocess_sub18.py')],
                                cwd=target, capture_output=True, text=True, timeout=60,
                                env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
