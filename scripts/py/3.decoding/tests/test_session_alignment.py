import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from test_decoding_contract import DECODING_DIR, load_utils_contract


class SessionAlignmentTests(unittest.TestCase):
    def test_selection_provenance_aligns_behavior(self):
        utils = load_utils_contract(
            "TrialAlignmentError",
            "align_paired_session_trials",
        )
        blocks = {
            1: pd.DataFrame({"trial": [0, 1, 2], "acc1": [1, 0, 1]}),
            2: pd.DataFrame({"trial": [0, 1], "acc1": [0, 1]}),
        }
        aligned = utils.align_paired_session_trials(
            blocks,
            {1: np.array([0, 2]), 2: np.array([1])},
            {1: np.array([0, 2]), 2: np.array([1])},
        )
        self.assertEqual(aligned["trial"].tolist(), [0, 2, 1])
        self.assertEqual(aligned["_behavior_session"].tolist(), [1, 1, 2])
        self.assertEqual(aligned["_epoch_selection"].tolist(), [0, 2, 1])

    def test_mismatched_or_reordered_selections_stop(self):
        utils = load_utils_contract(
            "TrialAlignmentError",
            "align_paired_session_trials",
        )
        blocks = {1: pd.DataFrame({"trial": [0, 1, 2]})}
        cases = (
            (np.array([0, 1]), np.array([0, 2])),
            (np.array([1, 0]), np.array([1, 0])),
            (np.array([0, 3]), np.array([0, 3])),
        )
        for r1, s2 in cases:
            with self.subTest(r1=r1.tolist(), s2=s2.tolist()):
                with self.assertRaisesRegex(utils.TrialAlignmentError, "session 1"):
                    utils.align_paired_session_trials(blocks, {1: r1}, {1: s2})

    def test_missing_session_provenance_stops(self):
        utils = load_utils_contract(
            "TrialAlignmentError",
            "align_paired_session_trials",
        )
        blocks = {1: pd.DataFrame({"trial": [0, 1]})}
        with self.assertRaisesRegex(utils.TrialAlignmentError, "session 键"):
            utils.align_paired_session_trials(
                blocks,
                {1: np.array([0, 1])},
                {},
            )

    def test_6_source_has_no_length_truncation_and_keeps_contract(self):
        source = (
            DECODING_DIR / "6.0.server_single_subject_generalization_session_compare.py"
        ).read_text(encoding="utf-8-sig")
        self.assertNotIn("n_min", source)
        self.assertIn('BEHAVIOR_FILE = PROJECT_ROOT / "data" / "behavior_for_behavior" / "data_wide_wmPred.txt"', source)
        self.assertIn("N_SPLITS = 100", source)
        self.assertIn("acc1", source)
        self.assertIn("generalization_results.npz", source)


if __name__ == "__main__":
    unittest.main()
