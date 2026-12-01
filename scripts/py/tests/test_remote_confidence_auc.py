"""The remote early/late reader keeps actual binary-label provenance."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

REMOTE = Path(__file__).resolve().parents[1]/'3.decoding(remote)'
sys.path.insert(0, str(REMOTE))


class RemoteConfidenceAUCTests(unittest.TestCase):
    def test_pure_auc_keeps_old_rule_and_rejects_unknown_direction(self):
        spec = importlib.util.spec_from_file_location('remote_confidence_group',
            REMOTE/'7.0.group_generalization_session_separate_permutation_cluster.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for subject, rule in [('sub1', 'abs1 < sub2.w1'), ('sub2', None)]:
                payload = dict(scores_gen_conf=np.full((2, 2), .6),
                               times_train=[0., .01], times_test=[0., .01])
                if rule:
                    payload['confidence_rule'] = rule
                np.savez(root/(subject+'.npz'), **payload)
            with patch.object(module, 'find_subjects', return_value=['sub1', 'sub2']), \
                    patch.object(module, 'find_npz', side_effect=lambda subject, stage: root/(subject+'.npz')):
                result = module.load_group_data('scores_gen_conf', 'early')
            self.assertEqual(result['subjects'], ['sub1'])
            self.assertEqual(result['source_confidence_rules'], ['abs1 < sub2.w1'])
            self.assertIn('confidence-label provenance', result['skipped'][0]['reason'])


if __name__ == '__main__':
    unittest.main()
