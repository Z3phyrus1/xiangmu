"""Real model and persistence checks for within-lock temporal generalization."""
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
from mne.decoding import SlidingEstimator, cross_val_multiscore
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class TemporalCoreTests(unittest.TestCase):
    def setUp(self):
        path = ROOT / "temporal_generalization.py"
        self.assertTrue(path.exists(), "The shared temporal-generalization core is missing")
        spec = importlib.util.spec_from_file_location("temporal_core_under_test", path)
        self.tg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.tg)
        rng = np.random.RandomState(12)
        self.y = np.tile([0, 1], 40)
        self.X = rng.normal(size=(80, 3, 4))
        self.X[:, 0, :] += self.y[:, None] * 3.0
        self.times = np.arange(4) / 100.0 - 0.02
        self.estimator = make_pipeline(
            StandardScaler(),
            LogisticRegression(solver="liblinear", random_state=12345),
        )

    def decode(self, **changes):
        settings = dict(X=self.X, y=self.y, times=self.times, estimator=self.estimator,
                        n_splits=3, test_size=0.25, random_state=12345,
                        scoring="roc_auc", n_jobs=1, min_class_n=2)
        settings.update(changes)
        with contextlib.redirect_stdout(io.StringIO()):
            return self.tg.run_temporal_decoding(**settings)

    def test_auc_diagonal_matches_sliding_and_keeps_trials_disjoint(self):
        result = self.decode()
        cv = StratifiedShuffleSplit(n_splits=3, test_size=0.25, random_state=12345)
        reference = cross_val_multiscore(
            SlidingEstimator(self.estimator, scoring="roc_auc", verbose=False),
            self.X, self.y, cv=cv, n_jobs=1,
        )
        self.assertEqual(result["scores_raw"].shape, (3, 4, 4))
        np.testing.assert_allclose(
            np.diagonal(result["scores_raw"], axis1=1, axis2=2), reference,
        )
        self.assertGreater(result["scores_mean"].mean(), 0.85)
        for expected, train, test in zip(
                cv.split(self.X, self.y), result["train_indices"], result["test_indices"]):
            np.testing.assert_array_equal(train, expected[0])
            np.testing.assert_array_equal(test, expected[1])
            self.assertEqual(np.intersect1d(train, test).size, 0)

    def test_ridge_r2_diagonal_matches_the_regression_source(self):
        y = np.linspace(-2.0, 2.0, 80)
        X = self.X.copy()
        X[:, 0, :] = y[:, None]
        estimator = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        result = self.decode(X=X, y=y, estimator=estimator, scoring="r2", min_class_n=0)
        cv = ShuffleSplit(n_splits=3, test_size=0.25, random_state=12345)
        expected = cross_val_multiscore(
            SlidingEstimator(estimator, scoring="r2", verbose=False), X, y, cv=cv, n_jobs=1,
        )
        np.testing.assert_allclose(np.diagonal(result["scores_raw"], axis1=1, axis2=2), expected)
        self.assertGreater(result["scores_mean"].mean(), 0.95)
        self.assertEqual(result["cv_kind"], "ShuffleSplit")

    def test_invalid_shapes_nonfinite_data_and_nonmonotonic_times_are_rejected(self):
        bad_x = self.X.copy()
        bad_x[0, 0, 0] = np.nan
        for changes in ({"X": bad_x}, {"y": self.y[:-1]}, {"times": self.times[::-1]},
                        {"test_size": 0.0}, {"n_splits": 0}, {"scoring": "accuracy"}):
            with self.subTest(changes=list(changes)):
                with self.assertRaises(ValueError):
                    self.decode(**changes)

    def test_single_class_and_constant_regression_targets_are_explicit_skips(self):
        with self.assertRaises(self.tg.InsufficientData):
            self.decode(y=np.zeros(80, dtype=int))
        with self.assertRaises(self.tg.InsufficientData):
            self.decode(y=np.ones(80), scoring="r2", min_class_n=0)

    def test_nested_source_c_selection_stays_inside_the_outer_training_folds(self):
        import temporal_inputs as inputs
        spec = next(s for s in inputs.condition_catalog(["gateabs2"]) if s["target"] == "acc1")
        estimator = inputs.make_estimator(spec, self.y, 12345, 0.25)
        result = self.decode(estimator=estimator, n_splits=2)
        reference = cross_val_multiscore(
            SlidingEstimator(estimator, scoring="roc_auc", verbose=False), self.X, self.y,
            cv=StratifiedShuffleSplit(n_splits=2, test_size=0.25, random_state=12345), n_jobs=1,
        )
        np.testing.assert_allclose(np.diagonal(result["scores_raw"], axis1=1, axis2=2), reference)
        model_json, actual_cv = self.tg.model_metadata(estimator, spec["model_kind"])
        self.assertIn("adaptive_minority_training_count", model_json)
        self.assertIn('"penalty":"l1"', model_json)
        self.assertEqual(actual_cv, 5)

    def test_changed_time_information_has_a_distinct_off_diagonal_pattern(self):
        X = self.X.copy()
        X[:, 0, 2] = -self.y * 5.0 + np.random.RandomState(23).normal(0, 0.1, 80)
        result = self.decode(X=X)
        self.assertGreater(result["scores_mean"][0, 0], 0.85)
        self.assertGreater(result["scores_mean"][2, 2], 0.95)
        self.assertLess(result["scores_mean"][0, 2], 0.1)

    def test_only_training_trials_fit_the_pipeline_scaler(self):
        fitted_means = []
        original = StandardScaler.fit

        def capture(scaler, X, y=None, **kwargs):
            result = original(scaler, X, y, **kwargs)
            fitted_means.append(scaler.mean_.copy())
            return result

        with patch.object(StandardScaler, "fit", capture):
            result = self.decode(n_splits=1)
        train = result["train_indices"][0]
        self.assertEqual(len(fitted_means), 4)
        for time, mean in enumerate(fitted_means):
            np.testing.assert_allclose(mean, self.X[train, :, time].mean(axis=0))

    def condition_fixture(self, target="acc1"):
        import temporal_inputs as inputs
        spec = next(s for s in inputs.condition_catalog(["standard"])
                    if s["lock"] == "s1" and s["target"] == target)
        epochs = mne.EpochsArray(
            self.X * 1e-6, mne.create_info(["Fz", "Cz", "Pz"], 100, "eeg"),
            tmin=self.times[0], verbose=False,
        )
        loaded = dict(
            epochs=epochs, labels=self.y.copy(), trial_indices=np.arange(80),
            trial_keys=np.array(["trial%d" % i for i in range(80)]),
            behavior=pd.DataFrame({"trial": np.arange(80), "acc1": self.y}),
            behavior_sessions=["79_1"], eeg_sessions=["sess1"],
            label_definition=target,
            metadata={"baseline": [-1.2, 0.0], "baseline_applied": True,
                      "crop": [self.times[0], self.times[-1]], "resample_hz": 100},
        )
        return spec, loaded

    def test_default_roots_publish_each_family_for_matching_group_inputs(self):
        import common_settings as settings
        import temporal_inputs as inputs
        import temporal_group
        _, loaded = self.condition_fixture()
        families = ("standard", "session_compare", "confidence_conditioned",
                    "confidence_distance", "gateabs2", "confidence_by_difficulty")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            results = root / "results" / ("cross_task_generalization_" + self.tg.CATEGORY)
            figures = root / "figures" / ("cross_task_generalization_" + self.tg.CATEGORY)
            # Cross-lock files share this root but must not enter same-lock groups.
            (results / "sub79").mkdir(parents=True)
            cross_file = results / "sub79" / "cross_lock_result.npz"
            np.savez_compressed(cross_file, generalization_schema="cross-lock", subject="sub79")
            for family in families:
                spec = inputs.condition_catalog([family])[0]
                data = dict(loaded, metadata=dict(loaded["metadata"]),
                            label_definition=spec["label_definition"])
                if family == "confidence_conditioned":
                    data["metadata"]["subset_definition"] = "abs1 < sub2.w1" if spec["subset"] == "low" else "abs1 >= sub2.w1"
                if family == "confidence_distance":
                    data["labels"] = np.linspace(-2, 2, 80)
                with patch.object(settings, "RESULTS_ROOT", str(root / "results")), \
                        patch.object(settings, "FIGURES_ROOT", str(root / "figures")), \
                        patch.object(inputs, "condition_catalog", return_value=[spec]), \
                        patch.object(inputs, "load_condition", return_value=data), \
                        contextlib.redirect_stdout(io.StringIO()):
                    result = self.tg.run_subject("sub79", families=[family],
                        n_splits=2, test_size=.25, n_jobs=1)
                self.assertEqual(result["done"], 1)
                expected = self.tg.result_path(results, "sub79", spec)
                self.assertEqual(Path(result["outputs"][0]), expected)
                self.assertTrue(expected.is_file())
                self.assertTrue((figures / "sub79" / family / (expected.stem + ".png")).is_file())
                group = temporal_group.collect_condition(results, spec)
                self.assertEqual(group["subjects"], ["sub79"], group["excluded"])
                self.assertEqual(group["excluded"], [])
            self.assertTrue(cross_file.is_file())
            self.assertEqual(len(list(results.rglob("*.npz"))), 7)

    def test_actual_saved_result_is_reusable_and_changed_input_is_recomputed(self):
        import temporal_inputs as inputs
        spec, loaded = self.condition_fixture()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(inputs, "condition_catalog", return_value=[spec]), \
                    patch.object(inputs, "load_condition", return_value=loaded), \
                    contextlib.redirect_stdout(io.StringIO()):
                opts = dict(result_root=root / "results", figure_root=root / "figures",
                            n_splits=2, test_size=0.25)
                first = self.tg.run_subject("sub79", families=["standard"], **opts)
                second = self.tg.run_subject("sub79", families=["standard"], **opts)
                self.assertEqual(first["done"], 1)
                self.assertEqual(second["reused"], 1)
                loaded["labels"] = 1 - loaded["labels"]
                third = self.tg.run_subject("sub79", families=["standard"], **opts)
                self.assertEqual(third["done"], 1)
            files = list((root / "results").rglob("*.npz"))
            self.assertEqual(len(files), 1)
            with np.load(files[0], allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["labels"], loaded["labels"])
                self.assertEqual(saved["scores_raw"].shape, (2, 4, 4))
                self.assertEqual(saved["status"].item(), "done")
                self.assertTrue(saved["input_fingerprint"].item())
            self.assertTrue(list((root / "figures").rglob("*.png")))
            import temporal_group
            collected = temporal_group.collect_condition(root / "results", spec)
            self.assertEqual(collected["subjects"], ["sub79"])
            self.assertEqual(collected["excluded"], [])
            self.assertEqual(collected["matrices"].shape, (1, 4, 4))

    def test_actual_regression_and_unbaselined_legacy_outputs_pass_group_reader(self):
        import temporal_inputs as inputs
        import temporal_group
        _, loaded = self.condition_fixture()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for family in ("confidence_distance", "session_legacy"):
                spec = next(s for s in inputs.condition_catalog([family])
                            if s["lock"] == "r1" and s["subset"] == "all")
                data = dict(loaded, metadata=dict(loaded["metadata"]),
                            label_definition=spec["label_definition"])
                if family == "confidence_distance":
                    data["labels"] = np.linspace(-2, 2, 80)
                else:
                    data["metadata"].update(baseline=[], baseline_applied=False)
                with patch.object(inputs, "condition_catalog", return_value=[spec]), \
                        patch.object(inputs, "load_condition", return_value=data), \
                        contextlib.redirect_stdout(io.StringIO()):
                    result = self.tg.run_subject("sub79", families=[family], result_root=root / "results",
                        figure_root=root / "figures", n_splits=2, test_size=0.25)
                self.assertEqual(result["done"], 1)
                group = temporal_group.collect_condition(root / "results", spec)
                self.assertEqual(group["subjects"], ["sub79"], group["excluded"])
                self.assertTrue(np.isfinite(group["matrices"]).all())

    def test_native_256hz_fif_to_fitted_output_to_group_preserves_actual_axis(self):
        import test_temporal_inputs as fixture_module
        import temporal_group
        fixture_module.TemporalReaderTests.setUpClass()
        fixture = fixture_module.TemporalReaderTests("test_standard_accuracy_needs_only_its_column_and_keeps_baseline")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        for session in (1, 2, 3, 4):
            path = fixture.eeg_root / "sub79" / (
                "clean_epochs_task2_ICA_sub79_rec_sess%d-epo.fif" % session)
            old = mne.read_epochs(path, preload=True, verbose=False)
            native = mne.EpochsArray(
                np.full((16, 2, 334), 4e-6), mne.create_info(["Fz", "Cz"], 256, "eeg"),
                metadata=old.metadata.copy(), tmin=-0.5, verbose=False,
            )
            native.save(path, overwrite=True, verbose=False)
        result = self.tg.run_subject("sub79", families=["standard"], conditions=["s2_acc1_all_all"],
            result_root=fixture.root / "results", figure_root=fixture.root / "figures",
            n_splits=2, test_size=0.25)
        self.assertEqual(result["done"], 1, result)
        spec = next(s for s in fixture.inputs.condition_catalog(["standard"])
                    if s["condition"] == "s2_acc1_all_all")
        collected = temporal_group.collect_condition(fixture.root / "results", spec)
        self.assertEqual(collected["subjects"], ["sub79"], collected["excluded"])
        self.assertAlmostEqual(collected["times"]["train_times"][0], -0.421875)
        with np.load(result["outputs"][0], allow_pickle=False) as saved:
            self.assertAlmostEqual(saved["crop_tolerance_s"].item(), 0.51 / 256)

    def test_invalid_global_options_do_not_load_or_replace_existing_results(self):
        import temporal_inputs as inputs
        spec, _ = self.condition_fixture()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "keep.npz"
            path.write_bytes(b"original")
            with patch.object(inputs, "condition_catalog", return_value=[spec]), \
                    patch.object(inputs, "load_condition") as load:
                for options in ({"n_splits": 0}, {"test_size": 0.0}, {"n_jobs": 0}, {"random_state": -1}):
                    with self.subTest(options=options), self.assertRaises(ValueError):
                        self.tg.run_subject("sub79", families=["standard"],
                            result_root=Path(temp), figure_root=Path(temp) / "figures", **options)
                load.assert_not_called()
            self.assertEqual(path.read_bytes(), b"original")
            self.assertEqual(list(Path(temp).rglob("*.npz")), [path])

    def test_corrupt_cached_sem_auc_and_zip_are_recomputed(self):
        import temporal_inputs as inputs
        spec, loaded = self.condition_fixture()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            opts = dict(result_root=root / "results", figure_root=root / "figures",
                        n_splits=2, test_size=0.25)
            with patch.object(inputs, "condition_catalog", return_value=[spec]), \
                    patch.object(inputs, "load_condition", return_value=loaded), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.tg.run_subject("sub79", families=["standard"], **opts)
                path = next((root / "results").rglob("*.npz"))
                with np.load(path, allow_pickle=False) as saved:
                    original = {key: saved[key].copy() for key in saved.files}
                for corruption in ("sem", "small_sem", "small_mean", "broadcast_mean", "auc", "zip"):
                    with self.subTest(corruption=corruption):
                        payload = {key: value.copy() for key, value in original.items()}
                        if corruption == "sem":
                            payload["scores_sem"][:] = np.nan
                        elif corruption == "small_sem":
                            payload["scores_sem"] += 5e-9
                        elif corruption == "small_mean":
                            payload["scores_mean"] += 5e-7
                        elif corruption == "broadcast_mean":
                            payload["scores_raw"][:] = 0.5
                            payload["scores_mean"] = np.asarray(0.5)
                            payload["scores_sem"][:] = 0.0
                        elif corruption == "auc":
                            payload["scores_raw"][:] = 2.0
                            payload["scores_mean"][:] = 2.0
                            payload["scores_sem"][:] = 0.0
                        if corruption == "zip":
                            path.write_bytes(b"PK\x03\x04broken ZIP")
                        else:
                            np.savez_compressed(path, **payload)
                        rerun = self.tg.run_subject("sub79", families=["standard"], **opts)
                        self.assertEqual(rerun["done"], 1, rerun)
                        self.assertEqual(rerun["reused"], 0)

    def test_failed_rerun_replaces_old_success_and_continues_other_conditions(self):
        import temporal_inputs as inputs
        first, loaded = self.condition_fixture()
        second, _ = self.condition_fixture("acc2")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(inputs, "condition_catalog", return_value=[first, second]), \
                    patch.object(inputs, "load_condition", return_value=loaded) as loader, \
                    contextlib.redirect_stdout(io.StringIO()):
                opts = dict(result_root=root / "results", figure_root=root / "figures",
                            n_splits=2, test_size=0.25)
                initial = self.tg.run_subject("sub79", families=["standard"], **opts)
                self.assertEqual(initial["done"], 2)
                loader.side_effect = [RuntimeError("missing aligned input"), loaded]
                rerun = self.tg.run_subject("sub79", families=["standard"], overwrite=True, **opts)
                self.assertEqual(rerun["error"], 1)
                self.assertEqual(rerun["done"], 1)
            bad_file = next(p for p in (root / "results").rglob("*.npz")
                            if first["condition"] in p.name)
            with np.load(bad_file, allow_pickle=False) as saved:
                self.assertEqual(saved["status"].item(), "error")
                self.assertNotIn("scores_mean", saved.files)
                self.assertIn("missing aligned input", saved["message"].item())
            self.assertFalse(bad_file.with_suffix(".csv").exists())
            self.assertFalse(list((root / "figures").rglob(bad_file.stem + ".png")))

    def test_interrupted_reload_invalidates_previous_success(self):
        import temporal_inputs as inputs
        spec, loaded = self.condition_fixture()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            opts = dict(result_root=root / "results", figure_root=root / "figures",
                        n_splits=2, test_size=0.25)
            with patch.object(inputs, "condition_catalog", return_value=[spec]), \
                    patch.object(inputs, "load_condition", return_value=loaded) as loader, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.tg.run_subject("sub79", families=["standard"], **opts)
                loader.side_effect = KeyboardInterrupt()
                with self.assertRaises(KeyboardInterrupt):
                    self.tg.run_subject("sub79", families=["standard"], overwrite=True, **opts)
            with np.load(next((root / "results").rglob("*.npz")), allow_pickle=False) as saved:
                self.assertEqual(saved["status"].item(), "error")
                self.assertNotIn("scores_mean", saved.files)
            self.assertFalse(list((root / "results").rglob("*temporal_generalization_*.csv")))
            self.assertFalse(list((root / "figures").rglob("*.png")))


if __name__ == "__main__":
    unittest.main()
