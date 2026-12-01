"""Public contracts for one maintenance source and isolated runtime copies.

These checks exercise profile semantics, real isolated imports, and the sync CLI.
They do not fit EEG models or rewrite any project runtime file.
"""
import ast
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np


PROJECT = Path(__file__).resolve().parents[3]
DRIVER = PROJECT / 'scripts/py/sync_common_modules.py'
BANKS = PROJECT / 'scripts/py/shared'
PROFILES = ('1.preprocessing', '2.statistical_analysis', '3.decoding',
            '3.decoding(remote)', '3.decoding_discrete', '3.decoding_nondiscrete',
            'eeg_common_baseline_v2')
UTIL_PATHS = ('scripts/utils.py', 'scripts/py/utils.py') + tuple(
    'scripts/py/' + name + '/utils.py' for name in PROFILES)
SETTINGS_PATHS = ('scripts/py/common_settings.py',) + tuple(
    'scripts/py/' + name + '/common_settings.py' for name in PROFILES)
MODERN_SETTINGS = ('scripts/py/common_settings.py',) + tuple(
    'scripts/py/' + name + '/common_settings.py' for name in
    ('1.preprocessing', '3.decoding', '3.decoding_discrete',
     '3.decoding_nondiscrete', 'eeg_common_baseline_v2'))
REMOVED_API = {
    'compute_accuracy_labels_from_raw_events', 'get_task1_accuracy_labels',
    'make_decoder_pipeline', 'make_generalizing_estimator',
    'make_logreg_cv_classifier', 'make_sliding_estimator',
    'plot_pre_ica_erp', 'plot_significant_window_patterns',
    'plot_temporal_generalization_with_contour', 'run_generalization_decoding',
}


def load_renderer():
    spec = importlib.util.spec_from_file_location('_shared_common_sync_test', DRIVER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def config_values(source, path):
    # Evaluate the rendered assignments, without importing unrelated EEG code.
    # This still exercises the real config expressions and fresh mutable values.
    tree = ast.parse(source, path)
    nodes = [node for node in tree.body if isinstance(node, (ast.Assign, ast.AnnAssign))]
    namespace = {'np': np, 'os': os, 'Path': Path,
                 '__file__': str(PROJECT / path), '__name__': '_configuration_contract'}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, 'exec'), namespace)
    return namespace


class SharedCommonModulesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sync = load_renderer()

    def cli(self, root, *options):
        return subprocess.run([sys.executable, str(DRIVER), '--root', str(root), *options],
                              cwd=root, capture_output=True, text=True,
                              encoding='utf-8', errors='replace', timeout=60)

    def test_all_active_profiles_render_standalone_modules(self):
        rendered = self.sync.render_modules()
        self.assertEqual(set(rendered), set(UTIL_PATHS + SETTINGS_PATHS))
        self.assertEqual(len(rendered), 17)
        for name, source in rendered.items():
            with self.subTest(path=name):
                self.assertIsInstance(source, str)
                compile(source, name, 'exec')
                tree = ast.parse(source, name)
                imports = [node.module or '' for node in ast.walk(tree)
                           if isinstance(node, ast.ImportFrom)]
                imports += [alias.name for node in ast.walk(tree)
                            if isinstance(node, ast.Import) for alias in node.names]
                self.assertFalse(any(value == 'sync_common_modules' or value == 'shared'
                                     or value.startswith('shared.') for value in imports))
                self.assertFalse(any(isinstance(node, ast.Call)
                                     and isinstance(node.func, ast.Name)
                                     and node.func.id in ('exec', 'eval') for node in tree.body))

    def test_profile_banks_declare_literal_target_maps(self):
        for name in ('utils.py', 'common_settings.py'):
            tree = ast.parse((BANKS / name).read_text(encoding='utf-8-sig'))
            maps = [node.value for node in tree.body if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == '__module_profiles__'
                            for target in node.targets)]
            self.assertEqual(len(maps), 1, name)
            profiles = ast.literal_eval(maps[0])
            self.assertIsInstance(profiles, dict)
            self.assertTrue(profiles)

    def test_scientific_parameters_and_category_paths_are_preserved(self):
        rendered = self.sync.render_modules()
        for name in MODERN_SETTINGS:
            with self.subTest(path=name):
                cs = config_values(rendered[name], name)
                self.assertEqual((cs['fmin'], cs['fmax']), (1, 30))
                self.assertEqual(cs['DIFFICULTY_THRESHOLD'], 1.)
                self.assertEqual(cs['DIFFICULTY_RULE'], 'hard = abs1 > 1')
                self.assertEqual(cs['CONFIDENCE_LABEL_DEFINITION'], 'abs1 >= sub2.w1')
                self.assertEqual(cs['S1_BASELINE_WINDOW'], (-1.2, 0.))
                self.assertEqual(cs['ica_args']['max_iter'], 3000)
                self.assertEqual(cs['ica_args']['random_state'], 12345)
                self.assertEqual(cs['ica_args']['n_components'], .99)
                self.assertEqual(cs['DEFAULT_N_SPLITS'], 100)
                self.assertEqual(cs['DEFAULT_TEST_SIZE'], .2)
                self.assertEqual(cs['DEFAULT_LOGREG_C'], 1.)
                self.assertEqual(cs['DEFAULT_MAX_ITER'], 3000)
                for lock, crop, accuracy in (('s1', (-.5, .3), 'acc1'),
                                              ('r1', (-.5, .3), 'acc1'),
                                              ('s2', (-.42, .3), 'acc2')):
                    self.assertEqual(cs['LOCK_CONFIGS'][lock]['crop'], crop)
                    self.assertEqual(cs['LOCK_CONFIGS'][lock]['baseline'], (-1.2, 0.))
                    self.assertEqual(cs['LOCK_CONFIGS'][lock]['resample_hz'], 100)
                    self.assertEqual(cs['LOCK_CONFIGS'][lock]['accuracy_column'], accuracy)
        for category in ('discrete', 'nondiscrete'):
            name = f'scripts/py/3.decoding_{category}/common_settings.py'
            cs = config_values(rendered[name], name)
            self.assertEqual(Path(cs['CLEAN_EEG_ROOT']).name, 'clean_' + category)
        remote = config_values(rendered['scripts/py/3.decoding(remote)/common_settings.py'], 'remote')
        self.assertEqual((remote['fmin'], remote['fmax']), (1, 30))
        self.assertEqual((remote['tmin_response'], remote['tmax_response']), (-.5, .3))
        np.testing.assert_allclose(remote['baseline_task2'], (-1.62, -.42))
        self.assertEqual(remote['ica_args']['max_iter'], 3000)
        old = config_values(rendered['scripts/py/2.statistical_analysis/common_settings.py'], 'old')
        self.assertEqual((old['fmin'], old['fmax']), (1, 40))
        self.assertEqual((old['tmin_response'], old['tmax_response']), (0., .24))
        self.assertEqual(old['ica_args']['max_iter'], 10)
        self.assertEqual(old['decoding_args']['n_splits'], 3)

    def test_config_mutations_are_isolated_and_confidence_stays_ast_visible(self):
        rendered = self.sync.render_modules()
        names = ['scripts/py/3.decoding_' + category + '/common_settings.py'
                 for category in ('discrete', 'nondiscrete')]
        configs = [config_values(rendered[name], name) for name in names]
        self.assertIsNot(configs[0]['filter_args'], configs[1]['filter_args'])
        self.assertIsNot(configs[0]['LOCK_CONFIGS'], configs[1]['LOCK_CONFIGS'])
        configs[0]['filter_args']['n_jobs'] = 99
        configs[0]['LOCK_CONFIGS']['s1']['crop'] = (-9., 9.)
        self.assertEqual(configs[1]['filter_args']['n_jobs'], -1)
        self.assertEqual(configs[1]['LOCK_CONFIGS']['s1']['crop'], (-.5, .3))
        for name in names:
            definitions = [ast.literal_eval(node.value) for node in ast.parse(rendered[name]).body
                           if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                              and target.id == 'CONFIDENCE_LABEL_DEFINITION' for target in node.targets)]
            self.assertEqual(definitions, ['abs1 >= sub2.w1'])

    def test_unused_api_removed_without_dropping_threshold_compatibility(self):
        rendered = self.sync.render_modules()
        for name in UTIL_PATHS:
            with self.subTest(path=name):
                names = {node.name for node in ast.parse(rendered[name]).body
                         if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
                compatibility = ({'compute_accuracy_labels_from_raw_events',
                                  'make_decoder_pipeline', 'make_sliding_estimator'}
                                 if '/2.statistical_analysis/' in name else set())
                self.assertEqual(names & REMOVED_API, compatibility)
                if '/2.statistical_analysis/' not in name:
                    self.assertIn('get_idsess_w_threshold', names)

    def test_default_check_is_read_only_and_write_recovers_staged_drift(self):
        rendered = self.sync.render_modules()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self.cli(root)
            self.assertNotEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertFalse(list(root.rglob('*')), 'Default check must not create runtime copies')
            write = self.cli(root, '--write')
            self.assertEqual(write.returncode, 0, write.stdout + write.stderr)
            for name, source in rendered.items():
                self.assertEqual((root / name).read_text(encoding='utf-8-sig'), source)
            self.assertEqual(self.cli(root, '--check').returncode, 0)
            target = root / 'scripts/py/3.decoding_discrete/utils.py'
            drift = target.read_bytes() + b'\n# deliberate local drift\n'
            target.write_bytes(drift)
            marker = root / 'preserve_unrelated.txt'
            marker.write_text('keep', encoding='utf-8')
            check = self.cli(root, '--check')
            self.assertNotEqual(check.returncode, 0, check.stdout + check.stderr)
            self.assertEqual(target.read_bytes(), drift)
            self.assertEqual(self.cli(root, '--write').returncode, 0)
            self.assertEqual(target.read_text(encoding='utf-8-sig'), rendered['scripts/py/3.decoding_discrete/utils.py'])
            self.assertEqual(marker.read_text(encoding='utf-8'), 'keep')
            self.assertEqual(self.cli(root).returncode, 0)

    def test_changing_bank_changes_profiles_without_changing_legacy_parameters(self):
        original = self.sync.render_modules()
        with tempfile.TemporaryDirectory() as directory:
            banks = Path(directory)
            for name in ('utils.py', 'common_settings.py'):
                shutil.copy2(BANKS / name, banks / name)
            target = banks / 'common_settings.py'
            text = target.read_text(encoding='utf-8-sig')
            assignments = [node for node in ast.parse(text).body if isinstance(node, ast.Assign)
                           and any(isinstance(value, ast.Name) and value.id == 'DIFFICULTY_THRESHOLD'
                                   for value in node.targets)]
            self.assertEqual(len(assignments), 1, 'The maintained threshold must have one definition')
            node = assignments[0]
            lines = text.splitlines(keepends=True)
            lines[node.lineno - 1:node.end_lineno] = ['DIFFICULTY_THRESHOLD = 1.25\n']
            target.write_text(''.join(lines), encoding='utf-8', newline='\n')
            changed = self.sync.render_modules(source_dir=banks)
            self.assertEqual(set(changed), set(original))
            for name in MODERN_SETTINGS:
                self.assertEqual(config_values(changed[name], name)['DIFFICULTY_THRESHOLD'], 1.25)
                self.assertEqual(config_values(original[name], name)['DIFFICULTY_THRESHOLD'], 1.)
            legacy = 'scripts/py/2.statistical_analysis/common_settings.py'
            old = config_values(changed[legacy], legacy)
            self.assertEqual(old['fmax'], 40)
            self.assertEqual(old['ica_args']['max_iter'], 10)
            self.assertTrue(all(changed[name] == original[name] for name in UTIL_PATHS))

    def test_staged_utils_import_locally_without_the_project_tree(self):
        rendered = self.sync.render_modules()
        probe = '''
import os, sys
from pathlib import Path
sys.path.insert(0, os.getcwd())
import utils
import common_settings as CS
import pandas as pd
assert Path(utils.__file__).resolve().parent == Path.cwd().resolve(), (utils.__file__, os.getcwd(), sys.path)
assert Path(CS.__file__).resolve().parent == Path.cwd().resolve(), (CS.__file__, os.getcwd(), sys.path)
assert utils.CS is CS
assert Path(CS.CLEAN_EEG_ROOT).name == 'clean_discrete'
assert CS.DIFFICULTY_THRESHOLD == 1.0
labels, values = utils.make_confidence_label(pd.DataFrame({'abs1':[.99,1.,1.01]}),1.)
assert labels.tolist() == [0,1,1]
assert values.tolist() == [.99,1.,1.01]
request = utils.resolve_decoding_request('sub18','s1','w1','sliding')
assert request['label_definition'] == 'abs1 >= sub2.w1'
assert callable(utils.load_selected_subject)
print('isolated utils/settings import and label boundaries passed')
'''
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('utils.py', 'common_settings.py'):
                (root / name).write_text(rendered['scripts/py/3.decoding_discrete/' + name], encoding='utf-8')
            shutil.copy2(PROJECT / 'scripts/py/3.decoding_discrete/eeg_baseline.py', root / 'eeg_baseline.py')
            env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
            result = subprocess.run([sys.executable, '-I', '-c', probe], cwd=root, env=env,
                                    capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('isolated utils/settings import', result.stdout)


if __name__ == '__main__':
    unittest.main(verbosity=2)
