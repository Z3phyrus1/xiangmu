import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

PATH = Path(__file__).resolve().parents[1] / 'audit_confidence_label_results.py'
spec = importlib.util.spec_from_file_location('confidence_audit', PATH)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class ConfidenceResultAuditTests(unittest.TestCase):
    def test_complement_invariance_and_one_side_reversal(self):
        y = np.array([0, 1, 0, 1, 0, 1])
        score = np.array([.1, .6, .7, .8, .3, .4])
        original = roc_auc_score(y, score)
        self.assertAlmostEqual(roc_auc_score(1-y, -score), original)
        self.assertAlmostEqual(roc_auc_score(y, -score), 1-original)

    def test_read_only_inventory_distinguishes_groups_and_sign(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            old = 'high=1 if w1 > abs1; low=0 if w1 <= abs1'
            pattern = root/'w1_patterns.npz'
            np.savez(pattern, confidence_rule=old, patterns=np.ones((2, 3)))
            before = pattern.read_bytes()
            result = audit.inspect(pattern)
            self.assertEqual(result['polarity'], 'legacy_low_lt')
            self.assertIn('recompute_patterns', result['action'])
            self.assertEqual(before, pattern.read_bytes())
            cell = root/'confidence_conditioned.npz'
            np.savez(cell, confidence_rule=old)
            self.assertIn('remap_high_low', audit.inspect(cell)['action'])
            unknown = root/'sub1_w1.npz'
            np.savez(unknown, decode_type='w1')
            self.assertEqual(audit.inspect(unknown)['action'], 'inspect_provenance_before_reuse')

    def test_csv_output_refuses_existing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)/'audit.csv'
            audit.main(['--root', folder, '--output', str(output)])
            before = output.read_bytes()
            with self.assertRaises(FileExistsError):
                audit.main(['--root', folder, '--output', str(output)])
            self.assertEqual(before, output.read_bytes())

    def test_nested_generalization_metadata_and_unknown_filename_are_audited(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'s1_to_s2_w1_group.npz'
            np.savez(path, metadata_json=json.dumps(dict(target='w1', family='standard',
                                                        label_definition='abs1 < sub2.w1')))
            self.assertEqual(audit.inspect(path)['polarity'], 'legacy_low_lt')
            np.savez(path, scores_mean=[.6, .7])
            self.assertEqual(audit.inspect(path)['action'], 'inspect_provenance_before_reuse')

    def test_epoch_pattern_and_skipped_status_are_not_signed_model_arrays(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'sub1_s1_w1_scores.npz'
            np.savez(path, label_definition='abs1 < sub2.w1', epoch_pattern='clean_epochs_task1_ICA_*.fif',
                     t1_conf_pattern_status='skipped', scores_mean=[.6, .7])
            self.assertNotIn('recompute_patterns', audit.inspect(path)['action'])

    def test_pfi_archive_coefficients_and_intercepts_require_direction_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'sub1_pfi.npz'
            np.savez(path, label_definition='abs1 < sub2.w1', coefficients=np.ones((2, 3)),
                     intercepts=np.ones(2), subject_importance=np.ones((3, 3)))
            self.assertIn('signed', audit.inspect(path)['action'])


if __name__ == '__main__':
    unittest.main()
