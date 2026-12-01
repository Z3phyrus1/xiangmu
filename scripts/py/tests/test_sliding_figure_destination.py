"""Regression checks for flat, collision-safe group figure exports."""
import ast
import importlib.util
from pathlib import Path
import tempfile
import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]


def load_style():
    spec = importlib.util.spec_from_file_location('flat_group_style', BASE/'3.decoding/group_plot_style.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FigureDestinationTests(unittest.TestCase):
    def setUp(self):
        self.style = load_style()

    def test_every_category_and_legacy_is_flat_and_distinct(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = [root/'figures'/('group_sliding_permutation_cluster'+category)/'s1_w1_sliding'/'curve.png'
                     for category in ('', '_discrete', '_nondiscrete')]
            actual = [self.style.sliding_figure_path(path) for path in paths]
            self.assertEqual(len(set(actual)), 3)
            self.assertTrue(all(p.parent == root/'figures/group_sliding_category_comparison' for p in actual))

    def test_joint_profiles_and_session_panels_do_not_collide(self):
        root = Path('project/figures/group_sliding_category_comparison')
        actual = [self.style.sliding_figure_path(root/profile/'s1_w1_sliding'/kind)
                  for profile in ('all', 'session') for kind in ('category_comparison.png', 'difference.png')]
        self.assertEqual(len(set(actual)), 4)
        self.assertTrue(all(p.parent == root for p in actual))

    def test_idempotent_and_custom_output_is_respected(self):
        path = Path('project/figures/group_sliding_category_comparison/flat.png')
        self.assertEqual(self.style.sliding_figure_path(path), path)
        custom = Path('custom-output/curve.png')
        self.assertEqual(self.style.sliding_figure_path(custom), custom)

    def test_long_names_keep_extension_and_hash_identity(self):
        paths = [Path('project/figures')/('x'*170)/('y'*170+key+'.pdf') for key in ('a', 'b')]
        actual = [self.style.sliding_figure_path(path) for path in paths]
        self.assertNotEqual(actual[0], actual[1])
        self.assertTrue(all(len(p.name) <= 180 and p.suffix == '.pdf' for p in actual))

    def test_behavior_identity_keeps_full_rule_hash(self):
        rule = 'abcdef0123456789'*4
        path = Path('project/figures/group_behavior_difficulty_discrete/short_hash/s1_acc1/hard_easy.png')
        actual = self.style.sliding_figure_path(path, identity='rule_'+rule)
        self.assertIn(rule, actual.stem)
        self.assertEqual(self.style.sliding_figure_path(actual, identity='rule_'+rule), actual)

    def test_png_and_pdf_share_the_same_basename(self):
        original = Path('project/figures/group_sliding_permutation_cluster/s1_w1/curve')
        png = self.style.sliding_figure_path(original.with_suffix('.png'))
        pdf = self.style.sliding_figure_path(original.with_suffix('.pdf'))
        self.assertEqual(png.stem, pdf.stem)

    def test_actual_export_creates_only_flat_figure(self):
        with tempfile.TemporaryDirectory() as temp:
            old = Path(temp)/'figures/group_sliding_permutation_cluster/task1/curve.png'
            fig, ax = plt.subplots()
            try:
                ax.plot([0, 1], [.5, .6])
                new = self.style.save_sliding_figure(fig, old, dpi=45)
                self.assertTrue(new.is_file())
                self.assertFalse(old.exists())
                self.assertEqual(new.parent, Path(temp)/'figures/group_sliding_category_comparison')
            finally:
                plt.close(fig)

    def test_all_active_group_plotters_use_routed_export(self):
        files = []
        for folder in ('3.decoding', '3.decoding_discrete', '3.decoding_nondiscrete'):
            for path in (BASE/folder).glob('*.py'):
                source = path.read_text(encoding='utf-8-sig')
                if 'style_sliding_axis' not in source or path.name == 'group_plot_style.py':
                    continue
                files.append(path)
                tree = ast.parse(source)
                direct = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call)
                          and isinstance(node.func, ast.Attribute) and node.func.attr == 'savefig']
                self.assertFalse(direct, '{} still bypasses routing at {}'.format(path, direct))
        self.assertGreaterEqual(len(files), 34)


if __name__ == '__main__':
    unittest.main()
