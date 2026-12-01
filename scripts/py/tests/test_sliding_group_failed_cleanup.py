"""Exercise real cleanup wrappers with patched analysis and no scientific data."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'scripts/py'
ENTRIES = (
    ('3.decoding/25.0.group_dot_line_cross_decoding_cluster.py', '', 'dot_to_line'),
    ('3.decoding_discrete/39.0.group_dot_line_cross_decoding_cluster.py', '_discrete', 'dot_to_line'),
    ('3.decoding_discrete/43.0.group_dot_line_within_decoding_cluster.py', '_discrete', 'dot'),
    ('3.decoding_nondiscrete/39.0.group_dot_line_cross_decoding_cluster.py', '_nondiscrete', 'dot_to_line'),
    ('3.decoding_nondiscrete/43.0.group_dot_line_within_decoding_cluster.py', '_nondiscrete', 'dot'),
)


def namespace_for(relative, category):
    """Load production routing/wrappers without importing decoding dependencies."""
    path = BASE / relative
    namespace = dict(Path=Path, hashlib=hashlib, json=json, os=os, re=re,
                     CATEGORY=category.lstrip('_'), N_PERMUTATIONS=5000,
                     ALPHA=.05, RANDOM_STATE=12345, MIN_SUBJECTS=3)
    style = path.with_name('group_plot_style.py')
    tree = ast.parse(style.read_text(encoding='utf-8-sig'), str(style))
    # Module-level function definitions are inert; plotting classes/imports are
    # unnecessary for routing, and no estimator/statistical function is loaded.
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    for node in tree.body:
        if isinstance(node, ast.Assign):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    namespace[target.id] = value
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(style), 'exec'), namespace)
    tree = ast.parse(path.read_text(encoding='utf-8-sig'), str(path))
    wrappers = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name in ('condition_name', 'analyze_condition')]
    exec(compile(ast.Module(body=wrappers, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


class SlidingGroupFailedCleanupTests(unittest.TestCase):
    def fixture(self, entry):
        relative, category, direction = entry
        namespace = namespace_for(relative, category)
        temp_root = ROOT / 'tmp'
        temp_root.mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(prefix='cleanup_', dir=str(temp_root))
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        family = 'group_dot_line_within' if direction == 'dot' else 'group_dot_line_cross'
        figures = root / 'figures' / (family + category)
        results = root / 'results' / (family + category)
        condition = namespace['condition_name']('s1', 'w1', direction)
        original = figures / condition / (condition + '_group_cluster_perm' + category + '.png')
        actual = namespace['sliding_figure_path'](original)
        archive = results / condition / (condition + '_group_cluster_perm' + category + '.npz')
        actual.parent.mkdir(parents=True)
        archive.parent.mkdir(parents=True)
        actual.write_bytes(b'old successful figure')
        archive.write_bytes(b'old successful archive')
        unrelated = actual.parent / 'unrelated_figure.png'
        unrelated.write_bytes(b'keep figure')
        note = archive.parent / 'notes.txt'
        note.write_text('keep note', encoding='utf-8')

        def invoke():
            return namespace['analyze_condition'](root / 'missing_inputs', results, figures,
                                                  's1', 'w1', direction)

        status = archive.parent / ('group_status' + category + '.json')
        return namespace, invoke, actual, archive, status, unrelated, note

    def test_missing_input_invalidates_old_routed_figure_before_loading(self):
        for entry in ENTRIES:
            with self.subTest(entry=entry[0]):
                namespace, invoke, figure, archive, status, unrelated, note = self.fixture(entry)
                seen = []

                def missing_inputs(*args, **kwargs):
                    seen.append((figure.exists(), archive.exists()))
                    raise FileNotFoundError('no saved single-subject input')

                namespace['_analyze_condition'] = missing_inputs
                with self.assertRaisesRegex(FileNotFoundError, 'single-subject input'):
                    invoke()
                self.assertEqual(seen, [(False, False)])
                self.assertFalse(figure.exists())
                self.assertFalse(archive.exists())
                self.assertEqual(json.loads(status.read_text(encoding='utf-8'))['status'], 'failed')
                self.assertTrue(unrelated.exists())
                self.assertTrue(note.exists())

    def test_exception_after_new_export_removes_routed_figure_and_archive(self):
        for entry in ENTRIES:
            with self.subTest(entry=entry[0]):
                namespace, invoke, figure, archive, status, unrelated, note = self.fixture(entry)

                def incomplete_write(*args, **kwargs):
                    figure.write_bytes(b'new incomplete figure')
                    archive.write_bytes(b'new incomplete archive')
                    raise RuntimeError('interrupted after figure export')

                namespace['_analyze_condition'] = incomplete_write
                with self.assertRaisesRegex(RuntimeError, 'after figure export'):
                    invoke()
                self.assertFalse(figure.exists())
                self.assertFalse(archive.exists())
                self.assertEqual(json.loads(status.read_text(encoding='utf-8'))['status'], 'failed')
                self.assertTrue(unrelated.exists())
                self.assertTrue(note.exists())

    def test_success_retains_new_routed_figure(self):
        for entry in ENTRIES:
            with self.subTest(entry=entry[0]):
                namespace, invoke, figure, archive, status, unrelated, note = self.fixture(entry)

                def successful_write(*args, **kwargs):
                    figure.write_bytes(b'new successful figure')
                    archive.write_bytes(b'new successful archive')
                    return dict(status='done', n_subjects=4)

                namespace['_analyze_condition'] = successful_write
                self.assertEqual(invoke()['status'], 'done')
                self.assertEqual(figure.read_bytes(), b'new successful figure')
                self.assertEqual(json.loads(status.read_text(encoding='utf-8'))['status'], 'complete')
                self.assertTrue(unrelated.exists())
                self.assertTrue(note.exists())

    def test_skipped_condition_cannot_retain_old_successful_figure(self):
        for entry in ENTRIES:
            with self.subTest(entry=entry[0]):
                namespace, invoke, figure, archive, status, unrelated, note = self.fixture(entry)
                namespace['_analyze_condition'] = lambda *args, **kwargs: dict(status='skipped', n_subjects=0)
                self.assertEqual(invoke()['status'], 'skipped')
                self.assertFalse(figure.exists())
                self.assertFalse(archive.exists())
                self.assertEqual(json.loads(status.read_text(encoding='utf-8'))['status'], 'skipped')
                self.assertTrue(unrelated.exists())
                self.assertTrue(note.exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
