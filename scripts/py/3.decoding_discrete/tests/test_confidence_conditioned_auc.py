"""Synthetic FIF and real-model checks for all confidence-conditioned targets."""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import mne
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CATEGORY = ROOT.name.split("3.decoding_", 1)[1]
sys.path.insert(0, str(ROOT))
import common_settings as CS
import utils

CONDITIONS = (
    ("s1", "acc1", "low", "task1_stim_acc1_low_conf_auc"),
    ("s1", "acc1", "high", "task1_stim_acc1_high_conf_auc"),
    ("s1", "acc2", "low", "task1_stim_acc2_low_conf_auc"),
    ("s1", "acc2", "high", "task1_stim_acc2_high_conf_auc"),
    ("r1", "acc1", "low", "task1_resp_acc1_low_conf_auc"),
    ("r1", "acc1", "high", "task1_resp_acc1_high_conf_auc"),
    ("r1", "acc2", "low", "task1_resp_acc2_low_conf_auc"),
    ("r1", "acc2", "high", "task1_resp_acc2_high_conf_auc"),
    ("s2", "acc1", "low", "task2_stim_acc1_low_conf_auc"),
    ("s2", "acc1", "high", "task2_stim_acc1_high_conf_auc"),
    ("s2", "acc2", "low", "task2_stim_acc2_low_conf_auc"),
    ("s2", "acc2", "high", "task2_stim_acc2_high_conf_auc"),
)
PAIRS = (
    ("task1_stim_acc1", "s1", "acc1"),
    ("task1_stim_acc2", "s1", "acc2"),
    ("task1_resp_acc1", "r1", "acc1"),
    ("task1_resp_acc2", "r1", "acc2"),
    ("task2_stim_acc1", "s2", "acc1"),
    ("task2_stim_acc2", "s2", "acc2"),
)


def load_script(filename):
    spec = importlib.util.spec_from_file_location(
        "confidence_test_" + filename[:4].replace(".", "_"), ROOT / filename
    )
    module = importlib.util.module_from_spec(spec)
    # Historical group imports eagerly create real result directories.
    with patch.object(Path, "mkdir"):
        spec.loader.exec_module(module)
    return module


def unused_subject_cluster(scores, **kwargs):
    # Only bypass the unchanged CV-split plot statistic; fits below stay real.
    return np.zeros(scores.shape[1]), [], np.array([]), np.zeros(1)


class ConfidenceConditionedTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.behavior_dir = self.root / "behavior"
        self.eeg_dir = self.root / "eeg"
        self.behavior_dir.mkdir()
        (self.eeg_dir / "sub79").mkdir(parents=True)
        ids = np.arange(80)
        self.conf = ids % 2
        self.acc1 = (ids // 2) % 2
        self.acc2 = (ids // 4) % 2
        self.behavior = pd.DataFrame({
            "id": 79, "id_sess": "79_1", "block": 1, "trial": ids + 1,
            "abs1": np.where(self.conf, 1.5, 0.5),
            "acc1": self.acc1, "acc2": self.acc2,
        })
        self.behavior.to_csv(
            self.behavior_dir / "data_wide_wmPred.txt", sep=";", index=False
        )
        pd.DataFrame({"id": [79], "model": ["sub2"], "w1": [1.0]}).to_csv(
            self.behavior_dir / "fit_par.txt", sep=" ", index=False
        )
        for lock, task, tmin, n_times in (
            ("s1", "task1", -0.02, 6),
            ("r1", "response1", -0.02, 6),
            ("s2", "task2", -0.01, 5),
        ):
            rng = np.random.RandomState({"s1": 10, "r1": 20, "s2": 30}[lock])
            values = rng.normal(0, 1e-6, (80, 4, n_times))
            # S1 carries acc2, whereas acc1 is independently counterbalanced.
            values[:, 0, :] += self.acc2[:, None] * 7e-6
            md = pd.DataFrame({
                "lock": lock, "trial_id": ids,
                "trial_key": ["79:sess1:rec:%d" % i for i in ids],
                "n_trials": 80, "recording": "rec",
                "s1b_schema": "s1-common-mean-v2", "s1b_applied": False,
                "s1b_start_s": -1.2, "s1b_end_s": 0.0,
                "s1b_uV__Fz": 0.0, "s1b_uV__Cz": 0.0,
                "s1b_uV__Pz": 0.0, "s1b_uV__Oz": 0.0,
            })
            epochs = mne.EpochsArray(
                values, mne.create_info(["Fz", "Cz", "Pz", "Oz"], 100, "eeg"),
                tmin=tmin, metadata=md, verbose=False,
            )
            epochs.save(
                str(self.eeg_dir / "sub79" / (
                    "clean_epochs_%s_ICA_sub79_rec_sess1-epo.fif" % task
                )), overwrite=True, verbose=False,
            )
        self.single = load_script("11.0.single_subject_sliding_confidence_conditioned.py")
        self.group = load_script("12.0.group_sliding_confidence_conditioned_paired_ttest.py")

    def settings(self):
        stack = contextlib.ExitStack()
        stack.enter_context(patch.multiple(
            CS, CLEAN_EEG_ROOT=str(self.eeg_dir), BEHAVIOR_DIR=str(self.behavior_dir),
            RESULTS_ROOT=str(self.root / "results"),
            FIGURES_ROOT=str(self.root / "figures"),
            DEFAULT_N_SPLITS=3, DEFAULT_TEST_SIZE=0.25,
        ))
        locks = {key: dict(value) for key, value in CS.LOCK_CONFIGS.items()}
        locks["s1"]["crop"] = (-0.02, 0.03)
        locks["r1"]["crop"] = (-0.02, 0.03)
        locks["s2"]["crop"] = (-0.01, 0.03)
        stack.enter_context(patch.object(CS, "LOCK_CONFIGS", locks))
        stack.enter_context(patch.multiple(
            self.single, N_SPLITS=3, TEST_SIZE=0.25, N_PERMUTATIONS=8
        ))
        return stack

    def run_subject(self, loaded=None):
        with self.settings(), contextlib.ExitStack() as stack:
            if loaded is not None:
                stack.enter_context(patch.object(
                    self.single, "load_subject_common", return_value=loaded
                ))
            stack.enter_context(patch.object(
                self.single, "permutation_cluster_1samp_test",
                side_effect=unused_subject_cluster,
            ))
            stack.enter_context(patch.object(utils, "plot_with_cluster_highlight"))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            self.single.run_subject("sub79")
        path = self.root / "results" / (
            "confidence_conditioned_auc_" + CATEGORY
        ) / "sub79" / ("sub79_confidence_conditioned_auc_" + CATEGORY + ".npz")
        with np.load(path, allow_pickle=False) as bundle:
            return {key: bundle[key].copy() for key in bundle.files}

    def test_loader_reads_s1_and_both_accuracy_labels(self):
        with self.settings(), contextlib.redirect_stdout(io.StringIO()):
            data = self.single.load_subject_common("sub79")
        self.assertTrue("X_t1_stim" in data, "S1 epochs are missing")
        self.assertEqual(data["X_t1_stim"].shape, (80, 4, 6))
        np.testing.assert_array_equal(data["y_acc1"], self.acc1)
        np.testing.assert_array_equal(data["y_acc2"], self.acc2)
        np.testing.assert_array_equal(data["y_conf"], self.conf)
        self.assertTrue(data["ep_t1_stim"].metadata["s1b_applied"].all())

    def test_mismatched_s1_trial_keys_are_rejected(self):
        path = self.eeg_dir / "sub79/clean_epochs_task1_ICA_sub79_rec_sess1-epo.fif"
        ep = mne.read_epochs(str(path), preload=True, verbose=False)
        ep.metadata.loc[0, "trial_key"] = "wrong:trial"
        ep.save(str(path), overwrite=True, verbose=False)
        with self.settings(), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(utils.TrialAlignmentError):
                self.single.load_subject_common("sub79")

    def test_real_fits_save_twelve_distinct_conditions_and_correct_targets(self):
        saved = self.run_subject()
        for lock, target, confidence, prefix in CONDITIONS:
            with self.subTest(prefix=prefix):
                self.assertTrue(prefix + "_scores" in saved, prefix + " scores are missing")
                self.assertEqual(saved[prefix + "_status"].item(), "done")
                self.assertEqual(saved[prefix + "_load_data"].item(), lock)
                self.assertEqual(saved[prefix + "_decode_type"].item(), target)
                self.assertEqual(saved[prefix + "_confidence_group"].item(), confidence)
                indices = np.flatnonzero(self.conf == (1 if confidence == "high" else 0))
                np.testing.assert_array_equal(saved[prefix + "_trial_indices"], indices)
                expected = self.acc1 if target == "acc1" else self.acc2
                np.testing.assert_array_equal(saved[prefix + "_labels"], expected[indices])
                self.assertEqual(saved[prefix + "_scores"].shape[0], 3)
        self.assertGreater(saved["task1_stim_acc2_high_conf_auc_scores_mean"].mean(), 0.9)
        self.assertLess(saved["task1_stim_acc1_high_conf_auc_scores_mean"].mean(), 0.8)
        np.testing.assert_array_equal(
            saved["task1_resp_low_conf_auc_scores"],
            saved["task1_resp_acc1_low_conf_auc_scores"],
        )
        np.testing.assert_array_equal(
            saved["task2_stim_high_conf_auc_scores"],
            saved["task2_stim_acc1_high_conf_auc_scores"],
        )
        np.testing.assert_array_equal(saved["y_acc2"], self.acc2)
        behavior_path = self.root / "results" / (
            "confidence_conditioned_auc_" + CATEGORY
        ) / "sub79" / ("sub79_behavior_used_for_confidence_conditioned_auc_" + CATEGORY + ".csv")
        used = pd.read_csv(behavior_path)
        np.testing.assert_array_equal(used["y_acc2_for_auc"], self.acc2)
        # Read the actual fitted output through the group entry point as well.
        input_root = self.root / "results" / ("confidence_conditioned_auc_" + CATEGORY)
        with patch.object(self.group, "INPUT_ROOT", input_root), \
                contextlib.redirect_stdout(io.StringIO()):
            for key, lock, target in PAIRS:
                result = self.group.load_group_data(key, self.group.LOCKS[key])
                self.assertEqual(result["subjects"], ["sub79"])
                self.assertEqual(result["load_data"], lock)
                self.assertEqual(result["decode_type"], target)
                prefix = key + "_high_conf_auc"
                np.testing.assert_allclose(
                    result["high_data"][0], saved[prefix + "_scores_mean"]
                )

    def test_single_class_acc2_group_does_not_remove_other_conditions(self):
        with self.settings(), contextlib.redirect_stdout(io.StringIO()):
            data = self.single.load_subject_common("sub79")
        data["y_acc2"] = self.acc2.copy()
        data["y_acc2"][self.conf == 1] = 1
        data["beh_aligned"]["acc2"] = data["y_acc2"]
        saved = self.run_subject(loaded=data)
        for lock_prefix in ("task1_stim", "task1_resp", "task2_stim"):
            self.assertEqual(saved[lock_prefix + "_acc2_high_conf_auc_status"].item(), "skipped")
            self.assertNotIn(lock_prefix + "_acc2_high_conf_auc_scores", saved)
            self.assertEqual(saved[lock_prefix + "_acc2_low_conf_auc_status"].item(), "done")
            self.assertEqual(saved[lock_prefix + "_acc1_high_conf_auc_status"].item(), "done")

    def group_bundle(self, subject="sub79"):
        rank = int(subject[3:]) - 79
        payload = {
            "subject": subject,
            "preprocessing_schema": "s1-common-mean-v2",
            "baseline": [-1.2, 0.0], "crop_s1": [-0.5, 0.3],
            "crop_r1": [-0.5, 0.3], "crop_s2": [-0.42, 0.3],
            "resample_hz": 100, "n_splits": 100, "test_size": 0.2,
            "random_state": 12345, "logreg_c": 1.0,
            "analysis": "accuracy decoding within confidence conditions",
            "confidence_rule": "high=1 if abs1 >= w1; low=0 if abs1 < w1",
            "auc_label": "acc1,acc2", "auc_labels": ["acc1", "acc2"],
            "fit_par_model": "sub2",
            "confidence_conditioned_schema": "confidence-conditioned-accuracy-v2",
        }
        for lock, target, confidence, prefix in CONDITIONS:
            payload[prefix + "_status"] = "done"
            payload[prefix + "_message"] = "success"
            payload[prefix + "_load_data"] = lock
            payload[prefix + "_decode_type"] = target
            payload[prefix + "_confidence_group"] = confidence
            payload[prefix + "_times"] = [-0.02, 0.0, 0.02]
            low = np.array([0.53, 0.55, 0.54]) + rank * 0.002
            diff = np.array([0.01, 0.02, 0.015]) + rank * np.array([0.003, 0.002, 0.004])
            payload[prefix + "_scores_mean"] = low + (diff if confidence == "high" else 0)
        return payload

    def write_group_bundle(self, subject, payload):
        folder = self.root / "group_input" / subject
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / (
            subject + "_confidence_conditioned_auc_" + CATEGORY + ".npz"
        ), **payload)

    def test_group_reads_all_six_target_specific_high_low_pairs(self):
        for subject in ("sub79", "sub80", "sub81"):
            self.write_group_bundle(subject, self.group_bundle(subject))
        with patch.object(self.group, "INPUT_ROOT", self.root / "group_input"),                 contextlib.redirect_stdout(io.StringIO()):
            for key, lock, target in PAIRS:
                self.assertIn(key, self.group.LOCKS)
                data = self.group.load_group_data(key, self.group.LOCKS[key])
                self.assertEqual(data["subjects"], ["sub79", "sub80", "sub81"])
                self.assertEqual(data["load_data"], lock)
                self.assertEqual(data["decode_type"], target)
                self.assertEqual(data["diff_data"].shape, (3, 3))
            with patch.multiple(
                self.group, RESULT_ROOT=self.root / "group_results",
                FIGURE_ROOT=self.root / "group_figures",
            ):
                self.group.main()
        for key, lock, target in PAIRS:
            filename = key + "_group_confidence_conditioned_auc_ttest_" + CATEGORY + ".npz"
            with np.load(self.root / "group_results" / key / filename) as saved:
                self.assertEqual(saved["decode_type"].item(), target)
                self.assertEqual(saved["load_data"].item(), lock)
                self.assertTrue(np.isfinite(saved["p_fdr"]).all())

    def test_group_rejects_legacy_confidence_subsets_instead_of_swapping_silently(self):
        old = self.group_bundle("sub79")
        old["confidence_rule"] = "high=1 if w1 > abs1; low=0 if w1 <= abs1"
        self.write_group_bundle("sub79", old)
        self.write_group_bundle("sub80", self.group_bundle("sub80"))
        with patch.object(self.group, "INPUT_ROOT", self.root / "group_input"), contextlib.redirect_stdout(io.StringIO()):
            result = self.group.load_group_data("task1_stim_acc1", self.group.LOCKS["task1_stim_acc1"])
        self.assertEqual(result["subjects"], ["sub80"])
        self.assertIn("confidence", result["skipped"][0]["reason"].lower())

    def test_group_rejects_acc1_mislabeled_as_acc2(self):
        self.write_group_bundle("sub79", self.group_bundle("sub79"))
        corrupt = self.group_bundle("sub80")
        corrupt["task1_stim_acc2_high_conf_auc_decode_type"] = "acc1"
        self.write_group_bundle("sub80", corrupt)
        with patch.object(self.group, "INPUT_ROOT", self.root / "group_input"),                 contextlib.redirect_stdout(io.StringIO()):
            self.assertIn("task1_stim_acc2", self.group.LOCKS)
            info = self.group.LOCKS["task1_stim_acc2"]
            result = self.group.load_group_data("task1_stim_acc2", info)
        self.assertEqual(result["subjects"], ["sub79"])
        self.assertEqual(len(result["skipped"]), 1)
        self.assertIn("decode_type", result["skipped"][0]["reason"])

    def test_10_1_generated_template_includes_new_s1_and_acc2_loader(self):
        generator = load_script("11.1.generate_jobs_sliding_confidence_conditioned.py")
        folder = generator.generate_subject_bundle(["sub79"], self.root / "jobs")
        self.assertEqual(len(list(folder.glob("decode_*.py"))), 1)
        generated_path = folder / ("decode_sub79_" + CATEGORY + ".py")
        spec = importlib.util.spec_from_file_location("confidence_generated_test", generated_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with self.settings(), contextlib.redirect_stdout(io.StringIO()):
            data = module.load_subject_common("sub79")
        self.assertEqual(module.sub, "sub79")
        self.assertTrue("X_t1_stim" in data, "S1 epochs are missing")
        np.testing.assert_array_equal(data["y_acc2"], self.acc2)


if __name__ == "__main__":
    unittest.main()

