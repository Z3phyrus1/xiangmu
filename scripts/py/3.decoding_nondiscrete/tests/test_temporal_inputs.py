"""Source-faithful temporal-generalization conditions on small synthetic FIFs."""
import contextlib
from collections import Counter
import importlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import mne
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, Ridge
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import common_settings as CS
import utils


class TemporalInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = importlib.import_module("temporal_inputs")

    def spec(self, family, lock="r1", target="w1", subset="all", session_set="all"):
        return next(row for row in self.inputs.condition_catalog([family])
                    if (row["lock"], row["target"], row["subset"], row["session_set"])
                    == (lock, target, subset, session_set))

    def test_catalog_covers_active_families_and_preserves_seeds(self):
        rows = self.inputs.condition_catalog()
        self.assertEqual(Counter(row["family"] for row in rows), {
            "standard": 9, "sliding_all": 18, "confidence_by_difficulty": 6,
            "session_compare": 18, "session_legacy": 12,
            "confidence_conditioned": 12, "confidence_distance": 4, "gateabs2": 9,
        })
        self.assertEqual(len({(row["family"], row["condition"]) for row in rows}), 88)
        required = {"family", "condition", "lock", "target", "subset", "session_set",
                    "scoring", "chance_level", "seed_offset", "model_kind", "source",
                    "min_class_n", "label_definition"}
        for row in rows:
            self.assertTrue(required.issubset(row))
            self.assertEqual(row["condition"], "{lock}_{target}_{subset}_{session_set}".format(**row))
        self.assertEqual(self.spec("sliding_all", "s1", "r1")["seed_offset"], 2000)
        self.assertEqual(self.spec("confidence_conditioned", "s2", "acc2", "high")["seed_offset"], 11100)
        self.assertEqual(self.spec("confidence_distance", "s2", "s2_minus_w1")["seed_offset"], 1100)
        self.assertEqual(self.spec("confidence_conditioned", target="acc1", subset="low")["min_class_n"], 5)
        self.assertEqual(self.spec("gateabs2", subset="abs2_gt1")["min_class_n"], 3)
        self.assertEqual(self.spec("confidence_distance", target="abs1_minus_w1")["scoring"], "r2")
        for bad in (["missing"], ["standard", "standard"]):
            with self.assertRaises(ValueError):
                self.inputs.condition_catalog(bad)
        self.assertEqual(self.inputs.condition_catalog([]), [])

    def test_models_retain_each_sources_regularization_and_class_weights(self):
        y = np.tile([0, 1], 10)
        for family in ("standard", "sliding_all", "confidence_by_difficulty", "confidence_conditioned"):
            model = self.inputs.make_estimator(self.inputs.condition_catalog([family])[0], y, 17, .25)
            self.assertIsInstance(model, Pipeline)
            estimator = model.steps[-1][1]
            self.assertIsInstance(estimator, LogisticRegression)
            self.assertEqual((estimator.penalty, estimator.class_weight, estimator.solver),
                             ("l1", "balanced", "liblinear"))
            self.assertEqual(estimator.C, CS.DEFAULT_LOGREG_C)
            self.assertEqual(estimator.random_state, 17)
        for family in ("session_compare", "session_legacy"):
            model = self.inputs.make_estimator(self.inputs.condition_catalog([family])[0], y, 19, .2)
            estimator = model.steps[-1][1]
            self.assertEqual((estimator.penalty, estimator.class_weight, estimator.max_iter), ("l2", None, 1000))
        ridge = self.inputs.make_estimator(self.spec("confidence_distance", target="abs1_minus_w1"), y, 1, .2)
        self.assertIsInstance(ridge.steps[-1][1], Ridge)
        self.assertEqual(ridge.steps[-1][1].alpha, 1.)
        nested = self.inputs.make_estimator(self.spec("gateabs2", subset="abs2_gt1"), y, 21, .25)
        estimator = nested.steps[-1][1]
        self.assertIsInstance(estimator, LogisticRegressionCV)
        self.assertEqual((estimator.penalty, estimator.class_weight, estimator.cv), ("l1", "balanced", 5))
        np.testing.assert_allclose(estimator.Cs, np.logspace(-3, 3, 7))
        self.assertFalse(hasattr(estimator, "classes_"))


class TemporalReaderTests(TemporalInputTests):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.behavior_dir = self.root / "behavior"
        self.eeg_root = self.root / "eeg"
        self.behavior_dir.mkdir()
        (self.eeg_root / "sub79").mkdir(parents=True)
        ids = np.arange(16)
        self.ids = ids
        tables, long_rows = [], []
        for session in (1, 2, 3, 4):
            frame = pd.DataFrame({
                "id": 79, "id_sess": "79_%d" % session,
                "block": 1, "trial": ids + 1,
                "acc1": (ids // 2) % 2, "acc2": (ids // 4) % 2,
                "abs1": np.where(ids % 2, .5, 1.5),
                "abs2": np.where(ids % 2, 1.5, .5),
                "s1": np.where(ids % 2, -.5, 1.5),
                "s2": np.where(ids % 2, -1.5, .5),
            })
            tables.append(frame)
            for decision in (1, 2):
                for i in ids:
                    long_rows.append({"id": 79, "id_sess": "79_%d" % session,
                        "session": session, "block": 1, "trial": i + 1,
                        "decision": decision, "task": decision,
                        "acc": frame["acc%d" % decision].iloc[i],
                        "s": frame["s%d" % decision].iloc[i]})
            for lock, name in (("s1", "task1"), ("r1", "response1"), ("s2", "task2")):
                md = pd.DataFrame({
                    "subject": "sub79", "session": session, "lock": lock,
                    "trial_id": ids, "n_trials": len(ids), "recording": "rec",
                    "trial_key": ["sub79:sess%d:rec:%d" % (session, i) for i in ids],
                    "s1b_schema": "s1-common-mean-v2", "s1b_applied": False,
                    "s1b_start_s": -1.2, "s1b_end_s": 0.,
                    "s1b_uV__Fz": 2., "s1b_uV__Cz": 1.,
                })
                data = np.full((len(ids), 2, 131), 4e-6)
                epochs = mne.EpochsArray(data, mne.create_info(["Fz", "Cz"], 100, "eeg"),
                                         metadata=md, tmin=-.5, verbose=False)
                epochs.save(self.eeg_root / "sub79" / ("clean_epochs_%s_ICA_sub79_rec_sess%d-epo.fif" % (name, session)),
                            overwrite=True, verbose=False)
        self.behavior = pd.concat(tables, ignore_index=True)
        self.behavior.to_csv(self.behavior_dir / CS.BEHAVIOR_FILENAME, sep=";", index=False)
        pd.DataFrame(long_rows).to_csv(self.behavior_dir / "data_nu.txt", sep=";", index=False)
        pd.DataFrame({"id": [79], "model": ["sub2"], "w1": [1.]}).to_csv(
            self.behavior_dir / CS.FIT_PAR_FILENAME, sep=" ", index=False)
        self.settings = contextlib.ExitStack()
        self.addCleanup(self.settings.close)
        self.settings.enter_context(patch.multiple(CS, CLEAN_EEG_ROOT=str(self.eeg_root),
                                                   BEHAVIOR_DIR=str(self.behavior_dir)))
        self.settings.enter_context(contextlib.redirect_stdout(io.StringIO()))
        session_module = self.inputs._source_module("session")
        self.settings.enter_context(patch.multiple(session_module, EEG_ROOT=self.eeg_root,
            BEHAVIOR_PATH=self.behavior_dir / "data_nu.txt", FIT_PAR_PATH=self.behavior_dir / CS.FIT_PAR_FILENAME))

    def load(self, family, **selection):
        return self.inputs.load_condition("sub79", self.spec(family, **selection))

    def test_standard_accuracy_needs_only_its_column_and_keeps_baseline(self):
        self.behavior.drop(columns=["abs1", "acc2"]).to_csv(
            self.behavior_dir / CS.BEHAVIOR_FILENAME, sep=";", index=False)
        (self.behavior_dir / CS.FIT_PAR_FILENAME).unlink()
        data = self.load("standard", target="acc1")
        np.testing.assert_array_equal(data["labels"], self.behavior.acc1)
        np.testing.assert_array_equal(data["trial_indices"], np.arange(64))
        self.assertEqual(len(data["trial_keys"]), 64)
        np.testing.assert_allclose(data["epochs"].get_data(copy=False)[:, 0], 2e-6, atol=1e-12)
        self.assertTrue(data["epochs"].metadata.s1b_applied.all())
        with self.assertRaises(RuntimeError):
            self.load("standard", target="w1")

    def test_confidence_subsets_and_gate_match_original_trial_rows(self):
        confidence = (self.behavior.abs1 >= 1).to_numpy()
        for family, target, subset, mask in (
            ("sliding_all", "w1", "correct_acc2", self.behavior.acc2.eq(1).to_numpy()),
            ("confidence_by_difficulty", "w1", "hard", self.behavior.abs1.gt(1).to_numpy()),
            ("confidence_conditioned", "acc2", "high", confidence),
            ("confidence_conditioned", "acc1", "low", ~confidence),
            ("gateabs2", "acc1", "abs2_gt1", self.behavior.abs2.gt(1).to_numpy()),
        ):
            with self.subTest(family=family, target=target, subset=subset):
                data = self.load(family, target=target, subset=subset)
                expected = confidence.astype(int) if target == "w1" else self.behavior[target].to_numpy()
                np.testing.assert_array_equal(data["trial_indices"], np.flatnonzero(mask))
                np.testing.assert_array_equal(data["labels"], expected[mask])
                np.testing.assert_array_equal(data["trial_keys"], data["epochs"].metadata.trial_key)

    def test_confidence_threshold_equality_is_high_in_labels_and_subsets(self):
        self.behavior.loc[[0, 1, 2], "abs1"] = [.9, 1., 1.1]
        self.behavior.to_csv(self.behavior_dir / CS.BEHAVIOR_FILENAME, sep=";", index=False)
        standard = self.load("standard", target="w1")
        np.testing.assert_array_equal(standard["labels"][:3], [0, 1, 1])
        high = self.load("confidence_conditioned", target="acc1", subset="high")
        low = self.load("confidence_conditioned", target="acc1", subset="low")
        self.assertIn(1, high["trial_indices"])
        self.assertNotIn(1, low["trial_indices"])

    def test_dropped_eeg_trials_keep_full_behavior_indices(self):
        path = self.eeg_root / "sub79/clean_epochs_response1_ICA_sub79_rec_sess2-epo.fif"
        epochs = mne.read_epochs(path, preload=True, verbose=False)
        epochs = epochs[np.arange(1, 16)]
        epochs.save(path, overwrite=True, verbose=False)
        data = self.load("standard", target="acc2")
        expected = np.delete(np.arange(64), 16)
        np.testing.assert_array_equal(data["trial_indices"], expected)
        np.testing.assert_array_equal(data["labels"], self.behavior.acc2.to_numpy()[expected])

    def test_direction_is_joined_by_keys_even_if_source_order_differs(self):
        direction = self.behavior[["id", "id_sess", "block", "trial"]].copy()
        direction["r1"] = (np.arange(64) // 3) % 2
        direction["r2"] = (np.arange(64) // 5) % 2
        direction.sample(frac=1, random_state=3).to_csv(
            self.behavior_dir / CS.DIRECTION_BEHAVIOR_FILENAME, sep=";", index=False)
        data = self.load("sliding_all", lock="s2", target="r2")
        np.testing.assert_array_equal(data["labels"], direction.r2)
        duplicate = pd.concat([direction, direction.iloc[:1]], ignore_index=True)
        duplicate.to_csv(self.behavior_dir / CS.DIRECTION_BEHAVIOR_FILENAME, sep=";", index=False)
        with self.assertRaises(utils.TrialAlignmentError):
            self.load("sliding_all", lock="s2", target="r2")

    def test_session_selection_keeps_abs1_and_legacy_s2_keeps_abs2(self):
        for stage, sessions in (("early", [1, 2]), ("late", [3, 4])):
            selected = self.load("session_compare", lock="s2", session_set=stage)
            legacy = self.load("session_legacy", lock="s2", target="confidence2", session_set=stage)
            expected = np.tile((1 - self.ids % 2).astype(int), 2)
            np.testing.assert_array_equal(selected["labels"], expected)
            np.testing.assert_array_equal(legacy["labels"], 1 - expected)
            np.testing.assert_array_equal(selected["behavior_sessions"], sessions)
            self.assertTrue(selected["epochs"].metadata.s1b_applied.all())
            self.assertFalse(legacy["epochs"].metadata.s1b_applied.any())
            self.assertAlmostEqual(legacy["epochs"].times[-1], .8)
            self.assertAlmostEqual(selected["epochs"].times[-1], .3)

    def test_session_confidence_records_its_first_valid_fit_row_rule(self):
        pd.DataFrame({"id": [79, 79], "model": ["bayes", "sub2"], "w1": [.25, 1.]}).to_csv(
            self.behavior_dir / CS.FIT_PAR_FILENAME, sep=" ", index=False)
        session = self.load("session_compare", session_set="early")
        standard = self.load("standard")
        np.testing.assert_array_equal(session["labels"], np.ones(32, dtype=int))
        np.testing.assert_array_equal(standard["labels"], (self.behavior.abs1 >= 1).astype(int))
        self.assertIn("first valid subject", session["label_definition"])

    def test_regression_only_reads_requested_distance_column(self):
        self.behavior.drop(columns=["s2", "abs2", "acc1", "acc2"]).to_csv(
            self.behavior_dir / CS.BEHAVIOR_FILENAME, sep=";", index=False)
        for target, column in (("abs1_minus_w1", "abs1"), ("s1_minus_w1", "s1")):
            data = self.load("confidence_distance", target=target)
            np.testing.assert_array_equal(data["labels"], self.behavior[column].to_numpy() - 1.)
        with self.assertRaises(RuntimeError):
            self.load("confidence_distance", lock="s2", target="s2_minus_w1")

    def test_cache_does_not_share_mutable_results_or_failed_labels(self):
        cache = {}
        spec = self.spec("standard", target="acc1")
        first = self.inputs.load_condition("sub79", spec, cache)
        first["epochs"]._data[:] = 100
        first["behavior"].loc[:, "acc1"] = 7
        second = self.inputs.load_condition("sub79", spec, cache)
        np.testing.assert_array_equal(second["labels"], self.behavior.acc1)
        self.assertLess(second["epochs"].get_data(copy=False).max(), 1e-4)

    def test_malformed_lock_metadata_is_rejected(self):
        path = self.eeg_root / "sub79/clean_epochs_response1_ICA_sub79_rec_sess1-epo.fif"
        epochs = mne.read_epochs(path, preload=True, verbose=False)
        epochs.metadata.loc[0, "lock"] = "s2"
        epochs.save(path, overwrite=True, verbose=False)
        with self.assertRaises(utils.TrialAlignmentError):
            self.load("standard", target="acc1")

    def test_catalog_specs_cannot_change_scientific_parameters(self):
        for key, value in (("model_kind", "ridge"), ("seed_offset", 3),
                           ("scoring", "r2"), ("source", "other.py"), ("min_class_n", 1)):
            spec = {**self.spec("standard", target="acc1"), key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.inputs.load_condition("sub79", spec)

    def test_empty_subset_has_a_distinct_insufficient_condition_outcome(self):
        self.behavior["abs2"] = .5
        self.behavior.to_csv(self.behavior_dir / CS.BEHAVIOR_FILENAME, sep=";", index=False)
        with self.assertRaises(ValueError) as raised:
            self.load("gateabs2", target="acc1", subset="abs2_gt1")
        self.assertEqual(type(raised.exception).__name__, "InsufficientCondition")

    def test_invalid_w1_only_blocks_its_requested_conditions(self):
        pd.DataFrame({"id": [79], "model": ["sub2"], "w1": [np.inf]}).to_csv(
            self.behavior_dir / CS.FIT_PAR_FILENAME, sep=" ", index=False)
        with self.assertRaises(RuntimeError):
            self.load("standard", target="w1")
        data = self.load("standard", target="acc1")
        np.testing.assert_array_equal(data["labels"], self.behavior.acc1)

    def test_incomplete_requested_epoch_window_is_rejected(self):
        path = self.eeg_root / "sub79/clean_epochs_response1_ICA_sub79_rec_sess1-epo.fif"
        epochs = mne.read_epochs(path, preload=True, verbose=False).crop(tmax=.2)
        epochs.save(path, overwrite=True, verbose=False)
        with self.assertRaises(utils.TrialAlignmentError):
            self.load("standard", target="acc1")

    def native_rate_fifs(self, lock, sfreq, tmax=.8):
        name = {"s1": "task1", "r1": "response1", "s2": "task2"}[lock]
        for session in (1, 2, 3, 4):
            path = self.eeg_root / "sub79" / ("clean_epochs_%s_ICA_sub79_rec_sess%d-epo.fif" % (name, session))
            metadata = mne.read_epochs(path, preload=False, verbose=False).metadata.copy()
            n_times = int(round((tmax + .5) * sfreq)) + 1
            values = np.full((len(metadata), 2, n_times), 4e-6)
            epochs = mne.EpochsArray(values, mne.create_info(["Fz", "Cz"], sfreq, "eeg"),
                                     metadata=metadata, tmin=-.5, verbose=False)
            epochs.save(path, overwrite=True, verbose=False)

    def test_complete_native_rate_windows_preserve_sources_resampled_axes(self):
        for sfreq in (250, 256, 500, 1000):
            for family, lock, stage in (("standard", "r1", "all"),
                                         ("standard", "s2", "all"),
                                         ("session_legacy", "s2", "early")):
                with self.subTest(sfreq=sfreq, family=family, lock=lock):
                    self.native_rate_fifs(lock, sfreq)
                    spec = self.spec(family, lock=lock, target="acc2", session_set=stage)
                    blocks = [self.behavior.loc[self.behavior.id_sess.eq("79_%d" % s)].copy()
                              for s in ((1, 2) if stage == "early" else (1, 2, 3, 4))]
                    request = dict(CS.LOCK_CONFIGS[lock])
                    if family == "session_legacy":
                        request.update(baseline=None, crop=(-.5, .8), resample_hz=100)
                    source_epochs, _ = utils.read_selected_session_epochs(
                        self.eeg_root / "sub79", request, blocks,
                        ["sess%d" % s for s in ((1, 2) if stage == "early" else (1, 2, 3, 4))])
                    loaded = self.inputs.load_condition("sub79", spec)
                    np.testing.assert_array_equal(loaded["epochs"].times, source_epochs.times)
                    np.testing.assert_allclose(loaded["epochs"].get_data(copy=False),
                                               source_epochs.get_data(copy=False), atol=1e-12)
                    self.assertEqual(loaded["epochs"].info["sfreq"], 100.)

    def test_incomplete_native_rate_source_windows_remain_errors(self):
        for sfreq in (250, 256, 500, 1000):
            for family, lock, stage in (("standard", "r1", "all"),
                                         ("standard", "s2", "all"),
                                         ("session_legacy", "s2", "early")):
                with self.subTest(sfreq=sfreq, family=family, lock=lock):
                    self.native_rate_fifs(lock, sfreq, tmax=.2)
                    with self.assertRaises(utils.TrialAlignmentError):
                        self.load(family, lock=lock, target="acc2", session_set=stage)

    def test_native_crop_precision_is_saved_and_uses_largest_session_tolerance(self):
        self.native_rate_fifs("s2", 256)
        loaded = self.load("standard", lock="s2", target="acc2")
        self.assertEqual(loaded["metadata"]["crop_tolerance_s"], .51 / 256.)
        self.assertLess(loaded["epochs"].times[0], -.42)
        self.assertGreaterEqual(loaded["epochs"].times[0], -.42 - loaded["metadata"]["crop_tolerance_s"])
        path = self.eeg_root / "sub79/clean_epochs_task2_ICA_sub79_rec_sess2-epo.fif"
        epochs = mne.read_epochs(path, preload=True, verbose=False)
        epochs.resample(100)
        epochs.save(path, overwrite=True, verbose=False)
        precision = self.inputs._validate_source_windows(
            self.eeg_root / "sub79", CS.LOCK_CONFIGS["s2"], ["sess1", "sess2", "sess3", "sess4"])
        self.assertEqual(precision, .51 / 100.)

    def test_every_catalog_condition_reads_real_synthetic_fifs(self):
        direction = self.behavior[["id", "id_sess", "block", "trial"]].copy()
        direction["r1"] = (np.arange(64) // 3) % 2
        direction["r2"] = (np.arange(64) // 5) % 2
        direction.to_csv(self.behavior_dir / CS.DIRECTION_BEHAVIOR_FILENAME, sep=";", index=False)
        cache = {}
        for spec in self.inputs.condition_catalog():
            with self.subTest(family=spec["family"], condition=spec["condition"]):
                data = self.inputs.load_condition("sub79", spec, cache)
                self.assertEqual(len(data["epochs"]), len(data["labels"]))
                self.assertEqual(len(data["labels"]), len(data["trial_indices"]))
                self.assertTrue(np.isfinite(data["labels"]).all())

    def test_filter_metadata_records_thresholds_and_stable_rules(self):
        plain = self.load("standard", target="acc1")
        self.assertIn("no additional behavioral filter", plain["metadata"]["subset_definition"])
        with patch.object(CS, "DIFFICULTY_THRESHOLD", 1.2):
            hard = self.load("confidence_by_difficulty", subset="hard")
        self.assertEqual(hard["metadata"]["difficulty_threshold"], 1.2)
        self.assertEqual(hard["metadata"]["subset_definition"], "abs1 > 1.2")
        gate = self.load("gateabs2", target="acc2", subset="abs2_gt1")
        self.assertEqual(gate["metadata"]["abs2_filter_threshold"], 1.)
        self.assertEqual(gate["metadata"]["subset_definition"], "abs2 > 1")


if __name__ == "__main__":
    unittest.main()
