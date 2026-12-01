"""Four condition jobs per subject, standalone sources and robust shell paths."""
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

FOLDER=Path(__file__).resolve().parents[1]
CATEGORY='nondiscrete' if FOLDER.name.endswith('_nondiscrete') else 'discrete'


def load():
    spec=importlib.util.spec_from_file_location('within_generator_'+CATEGORY,
        FOLDER/'42.1.generate_jobs_dot_line_within_decoding.py')
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class WithinGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.m=load()

    def test_exact_four_conditions_and_project_root_are_frozen_per_subject(self):
        with tempfile.TemporaryDirectory() as name:
            out=self.m.generate_subject_bundle(['sub21','sub25'],Path(name)/'jobs')
            jobs=(out/'jobs.txt').read_text(encoding='utf-8').splitlines()
            self.assertEqual(len(jobs),8)
            self.assertEqual(json.loads((out/'subjects.json').read_text()),['sub21','sub25'])
            self.assertEqual(len(list(out.glob('decode_sub*.py'))),8)
            for subject in ('sub21','sub25'):
                for lock in ('s1','s2'):
                    for domain in ('dot','line'):
                        key=f'{subject}_{lock}_w1_{domain}_{CATEGORY}'
                        code=(out/f'decode_{key}.py').read_text(encoding='utf-8')
                        tree=ast.parse(code)
                        assignments={n.targets[0].id:n.value for n in tree.body
                            if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
                        for key2,wanted in [('sub',subject),('load_data',lock),('decode_type','w1'),('domain',domain)]:
                            self.assertEqual(ast.literal_eval(assignments[key2]),wanted)
                        node=assignments['PROJECT_ROOT']
                        self.assertIsInstance(node,ast.Call)
                        self.assertEqual(Path(ast.literal_eval(node.args[0])),self.m.PROJECT_ROOT)
                        shell=(out/f'proc_{key}.sh').read_text(encoding='utf-8')
                        self.assertTrue(shell.startswith('#!/bin/bash -l\n'))
                        self.assertIn('#SBATCH --cpus-per-task=4',shell)
                        self.assertNotIn('$SLURM_SUBMIT_DIR',shell)
                        self.assertIn(f'proc_{key}.sh',jobs)
            for dependency in ('utils.py','common_settings.py','eeg_baseline.py'):
                self.assertEqual((out/dependency).read_bytes(),(FOLDER/dependency).read_bytes())

    def test_generated_shells_have_valid_bash_syntax(self):
        bash=Path('D:/Git/bin/bash.exe')
        if not bash.is_file():
            self.skipTest('Git Bash unavailable')
        with tempfile.TemporaryDirectory() as name:
            out=self.m.generate_subject_bundle(['sub21'],Path(name)/'jobs')
            for shell in out.glob('*.sh'):
                result=subprocess.run([str(bash),'-n',str(shell)],capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)

    def test_existing_generation_directory_is_preserved(self):
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)
            (folder/'keep.txt').write_text('keep')
            with self.assertRaises(FileExistsError):
                self.m.generate_subject_bundle(['sub21'],folder)
            self.assertEqual((folder/'keep.txt').read_text(),'keep')

    def test_discovery_ignores_empty_subjects_and_wrong_names(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for subject in ('sub21','sub25','sub999','notes'):
                (root/subject).mkdir()
            (root/'sub21/clean_epochs_task1_ICA_test.fif').touch()
            (root/'sub25/clean_epochs_task2_ICA_test.fif').touch()
            (root/'notes/clean_epochs_task1_ICA_test.fif').touch()
            self.assertEqual(self.m.discover_subjects(root),['sub21','sub25'])

    def test_only_s1_s2_w1_dot_line_are_supported(self):
        for key,value in [('load_data',('r1',)),('decode_type',('acc1',)),('domain',('dot_to_line',))]:
            m=load()
            setattr(m,key,value)
            with self.subTest(key=key),self.assertRaises(ValueError):
                m._validate_configuration()


if __name__=='__main__':
    unittest.main()
