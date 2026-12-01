"""Cached LOSO/difficulty redraws must not run inference or modify archives."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

BASE = Path(__file__).resolve().parents[1]


class CachedRedrawTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('cached_group_replot', BASE/'replot_additional_sliding_groups.py')
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.times = np.arange(-.5, .3, .01)

    def test_loso_reuses_saved_cluster_and_sd_and_leaves_cache_unchanged(self):
        key = 's1_w1_dot_to_line_sliding_loso'
        path = self.root/'results/group_dot_line_loso_discrete'/key/'group.npz'
        path.parent.mkdir(parents=True)
        scores = np.array([.51+np.zeros(80), .54+np.zeros(80), .53+np.zeros(80)])
        np.savez(path, times=self.times, scores=scores, mean_auc=scores.mean(axis=0), sd_auc=scores.std(axis=0, ddof=1),
                 cluster_starts=[50], cluster_stops=[60], cluster_p_values=[.01],
                 metadata_json=json.dumps(dict(schema='dot-line-loso-group-v1', category='discrete',
                     load_data='s1', direction='dot_to_line', alpha=.05, category_difference_inference=False)))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        count = self.module.run(self.root, 'discrete', 'loso', scripts_root=BASE)
        self.assertEqual(count, 1)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        self.assertEqual(len(list((self.root/'figures/group_sliding_category_comparison').glob('*.png'))), 1)
        self.assertFalse((path.parent/'metadata.json').exists())

    def test_invalid_category_cache_cannot_generate_a_figure(self):
        path = self.root/'results/group_dot_line_loso_discrete/s1_w1_dot_to_line_sliding_loso/group.npz'
        path.parent.mkdir(parents=True)
        np.savez(path, times=self.times, metadata_json=json.dumps(dict(schema='dot-line-loso-group-v1', category='nondiscrete')))
        with self.assertRaises(ValueError):
            self.module.run(self.root, 'discrete', 'loso', scripts_root=BASE)
        self.assertFalse(list(self.root.rglob('*.png')))

    def test_behavior_saved_masks_and_full_rule_identity(self):
        rule = '0123456789abcdef'*4
        key = 's2_acc1_behavior_difficulty'
        path = self.root/'results/group_behavior_difficulty_nondiscrete'/rule[:12]/key/'group.npz'
        path.parent.mkdir(parents=True)
        values = dict(times=self.times, schema='behavior-threshold-decoding-v1', rule_sha256=rule,
                      config_json=json.dumps(dict(lock='s2', target='acc1', rule_sha256=rule)),
                      hard=np.full((4, 80), .53), easy=np.full((4, 80), .51))
        for name in ('hard', 'easy', 'difference'):
            values[name+'_significant'] = np.arange(80) > 70
        np.savez(path, **values)
        before = path.read_bytes()
        self.assertEqual(self.module.run(self.root, 'nondiscrete', 'behavior', scripts_root=BASE), 1)
        figures = list((self.root/'figures/group_sliding_category_comparison').glob('*.png'))
        self.assertEqual(len(figures), 1)
        self.assertIn(rule, figures[0].stem)
        self.assertEqual(path.read_bytes(), before)

    def test_empty_cache_is_reported_without_fitting(self):
        self.assertEqual(self.module.run(self.root, 'discrete', 'loso', scripts_root=BASE), 0)
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
