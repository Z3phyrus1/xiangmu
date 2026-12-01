"""Numerical ERP checks: time alignment, baseline, weighting and channel identity."""
from pathlib import Path
import sys
import tempfile
import unittest

import mne
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plot_clean_epochs_erp as erp


def make_epochs(data, names, tmin, sfreq=100):
    return mne.EpochsArray(
        np.asarray(data, dtype=float), mne.create_info(names, sfreq, "eeg"),
        tmin=tmin, baseline=None, verbose=False,
    )


class ERPTests(unittest.TestCase):
    def test_legacy_s2_removes_inclusive_prefix_and_keeps_zero_sample(self):
        # 121 baseline samples + 73 true S2 samples (-.42 to .30 at 100 Hz).
        data = np.full((2, 1, 194), 2e-6)
        data[:, :, 121:] = 5e-6
        data[:, :, 163] = 11e-6  # S2 sample 42 = 0 seconds.
        result = erp.epochs_to_erp(make_epochs(data, ["O1"], -1.62), "S2")
        np.testing.assert_allclose(result.times[[0, 42, -1]], [-.42, 0, .3], atol=1e-12)
        self.assertEqual(len(result.times), 73)
        self.assertEqual(np.argmax(result.data[0]), 42)
        np.testing.assert_allclose(result.data[0, [0, 42]], [3e-6, 9e-6], atol=1e-12)

    def test_legacy_response_prefix_and_p_includes_po_but_excludes_cp(self):
        data = np.full((1, 3, 202), 1e-6)
        data[:, :, 121:] = 4e-6
        result = erp.epochs_to_erp(make_epochs(data, ["Pz", "PO7", "CPz"], -1.7), "R1")
        self.assertEqual(result.ch_names, ("Pz", "PO7"))
        np.testing.assert_allclose(result.times[[0, 50, -1]], [-.5, 0, .3], atol=1e-12)
        np.testing.assert_allclose(result.data, 3e-6, atol=1e-12)

    def test_s1_baseline_includes_zero_and_does_not_modify_input(self):
        data = np.full((2, 2, 151), 2e-6)
        data[:, :, 121:] = 8e-6
        epochs = make_epochs(data, ["O1", "PO7"], -1.2)
        result = erp.epochs_to_erp(epochs, "S1")
        self.assertEqual(result.ch_names, ("O1",))
        np.testing.assert_allclose(result.data[0, :121], 0, atol=1e-12)
        np.testing.assert_allclose(result.data[0, 121:], 6e-6, atol=1e-12)
        np.testing.assert_array_equal(epochs.get_data(copy=False), data)

    def test_v2_uses_stored_s1_mean_instead_of_local_target_mean(self):
        epochs = make_epochs(np.full((2, 1, 73), 9e-6), ["O1"], -.42)
        epochs.metadata = pd.DataFrame({
            "trial_key": ["rec:0", "rec:1"], "s1b_schema": ["s1-common-mean-v2"] * 2,
            "s1b_applied": [False] * 2, "s1b_start_s": [-1.2] * 2,
            "s1b_end_s": [0.] * 2, "s1b_uV__O1": [1., 3.],
        })
        result = erp.epochs_to_erp(epochs, "S2")
        np.testing.assert_allclose(result.data, 7e-6, atol=1e-12)
        self.assertEqual(result.format, "v2")
        self.assertFalse(epochs.metadata.s1b_applied.any())

    def test_unknown_or_locally_corrected_legacy_is_rejected(self):
        epochs = make_epochs(np.zeros((1, 1, 73)), ["O1"], -.42)
        with self.assertRaises(ValueError):
            erp.epochs_to_erp(epochs, "S2")
        epochs = make_epochs(np.zeros((1, 1, 151)), ["O1"], -1.2)
        epochs.apply_baseline((-1.2, 0), verbose=False)
        with self.assertRaises(ValueError):
            erp.epochs_to_erp(epochs, "S1")

    def test_explicit_roi_channels_include_frontocentral_and_correct_trials(self):
        data = np.zeros((3, 3, 151))
        data[:, 0, 121:] = np.array([2., 100., 6.])[:, None] * 1e-6
        data[:, 1, 121:] = np.array([4., 100., 8.])[:, None] * 1e-6
        epochs = make_epochs(data, ["Fz", "Cz", "O1"], -1.2)
        result = erp.epochs_to_erp(epochs[[0, 2]], "S1", channels=["Fz", "Cz"])
        self.assertEqual(result.ch_names, ("Fz", "Cz"))
        self.assertEqual(result.n_epochs, 2)
        np.testing.assert_allclose(result.data[:, 121:], np.repeat([[4e-6], [6e-6]], 30, axis=1))

    def test_trials_are_weighted_and_channels_matched_by_name(self):
        a = erp.ERP(("O1", "O2"), np.array([0., .01]), np.array([[1., 1.], [10., 10.]]), 1, "legacy", "test")
        b = erp.ERP(("O2", "O1"), np.array([0., .01]), np.array([[20., 20.], [3., 3.]]), 3, "legacy", "test")
        result = erp.combine_erps([a, b])
        self.assertEqual(result.n_epochs, 4)
        np.testing.assert_allclose(result.data, [[2.5, 2.5], [17.5, 17.5]])

    def test_mixed_formats_cannot_be_pooled(self):
        args = (("O1",), np.array([0.]), np.zeros((1, 1)), 1)
        with self.assertRaises(ValueError):
            erp.combine_erps([erp.ERP(*args, "legacy", "a"), erp.ERP(*args, "v2", "a")])

    def test_discovery_ignores_ar_and_preserves_subject_and_session(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for subject in ("sub18", "sub19"):
                folder = root / subject
                folder.mkdir()
                for session in (1, 3, 4):
                    for prefix in ("clean", "AR"):
                        (folder / f"{prefix}_epochs_task1_ICA_{subject}_abc_sess{session}-epo.fif").touch()
            groups = erp.discover_files(root, (3, 4))
            self.assertEqual(set(groups), {("sub18", "S1", 3), ("sub18", "S1", 4), ("sub19", "S1", 3), ("sub19", "S1", 4)})
            self.assertTrue(all(len(paths) == 1 for paths in groups.values()))


if __name__ == "__main__":
    unittest.main()
