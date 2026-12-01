"""Scientific contracts for model-aligned sensor attribution."""
import importlib.util
from pathlib import Path
import sys
import unittest
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import utils


class ChannelAttributionCoreTests(unittest.TestCase):
    def setUp(self):
        path = ROOT / "channel_attribution.py"
        self.assertTrue(path.exists(), "channel attribution core is not implemented")
        spec = importlib.util.spec_from_file_location("channel_attribution_core_under_test", str(path))
        self.core = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.core)
        rng = np.random.RandomState(7)
        self.y = np.tile([0, 1], 80)
        self.X = rng.normal(size=(160, 3, 3))
        self.X[:, 0, :] += (self.y[:, None] * 2 - 1) * 2.5
        self.times = np.array([0., .01, .02])
        self.names = np.array(["Cz", "Pz", "Oz"])

    def compute(self, X=None, **kwargs):
        settings = dict(n_splits=3, test_size=.25, random_state=13, n_repeats=4)
        settings.update(kwargs)
        return self.core.compute_channel_attribution(
            self.X if X is None else X, self.y, self.times, self.names, **settings)

    def test_baseline_matches_existing_auc_and_signal_channel_matters(self):
        overlapping = self.X.copy()
        overlapping[:, 0, :] -= (self.y[:, None] * 2 - 1) * 1.8
        overlap_result = self.compute(overlapping)
        reference = utils.run_sliding_decoding_core(
            overlapping, self.y, self.times, n_splits=3, test_size=.25, random_state=13, n_jobs=1)
        np.testing.assert_allclose(overlap_result["baseline_auc"], reference["scores"], rtol=0, atol=1e-12)
        self.assertLess(float(overlap_result["baseline_auc"].mean()), .99)
        result = self.compute()
        np.testing.assert_allclose(result["delta_auc"],
            result["baseline_auc"][:, None, :] - result["permuted_auc"])
        self.assertGreater(result["delta_auc"][:, 0, :].mean(), .3)
        self.assertGreater(result["delta_auc"][:, 0, :].mean(),
                           result["delta_auc"][:, 1:, :].mean() + .2)

    def test_original_unit_filters_and_haufe_patterns_have_no_added_sensor_mean(self):
        result = self.compute()
        shifted = self.compute(self.X + np.array([2., -3., 4.])[None, :, None])
        for time_index in range(3):
            model = utils.make_fixed_logreg_classifier(random_state=13)
            model.fit(self.X[:, :, time_index], self.y)
            expected_decision = model.decision_function(self.X[:, :, time_index])
            np.testing.assert_allclose(
                self.X[:, :, time_index] @ result["filters"][:, time_index]
                + result["intercepts"][time_index], expected_decision, atol=1e-12)
            np.testing.assert_allclose(result["patterns"][:, time_index],
                np.cov(self.X[:, :, time_index], rowvar=False)
                @ result["filters"][:, time_index], atol=1e-12)
        np.testing.assert_allclose(result["patterns"], shifted["patterns"], atol=1e-10)
        np.testing.assert_allclose(result["filters"], shifted["filters"], atol=1e-10)

    def test_fast_permutation_is_the_same_as_actual_pipeline_decisions(self):
        train, test = next(StratifiedShuffleSplit(n_splits=1, test_size=.25, random_state=13)
                           .split(self.X, self.y))
        models, filters, decisions = [], [], []
        for t in range(3):
            model = utils.make_fixed_logreg_classifier(random_state=13)
            model.fit(self.X[train, :, t], self.y[train])
            models.append(model)
            filters.append(model[-1].coef_[0] / model[0].scale_)
            decisions.append(model.decision_function(self.X[test, :, t]))
        perm = np.random.RandomState(4).permutation(len(test))
        actual = self.core._permuted_decision_scores(
            self.X[test], np.stack(decisions, axis=1), np.stack(filters, axis=1), 0, perm)
        permuted = self.X[test].copy()
        permuted[:, 0, :] = permuted[perm, 0, :]
        for t, model in enumerate(models):
            expected = model.decision_function(permuted[:, :, t])
            np.testing.assert_allclose(actual[:, t], expected, atol=1e-12)
            self.assertEqual(roc_auc_score(self.y[test], actual[:, t]),
                             roc_auc_score(self.y[test], expected))

    def test_reproducible_no_mutation_progress_and_npz_safe(self):
        before = self.X.copy()
        progress = []
        result = self.compute(progress=lambda done, total: progress.append((done, total)))
        again = self.compute()
        np.testing.assert_array_equal(self.X, before)
        np.testing.assert_array_equal(result["permuted_auc"], again["permuted_auc"])
        self.assertEqual(progress, [(1, 3), (2, 3), (3, 3)])
        self.assertEqual(result["schema_version"], "channel-attribution-v1")
        self.assertEqual(result["permutation_unit"], "heldout_trial_whole_channel_trajectory")
        for name, value in result.items():
            self.assertNotEqual(np.asarray(value).dtype.kind, "O", name)

    def test_invalid_inputs_are_rejected(self):
        bad_cases = [dict(X=self.X[:, :, :2]), dict(X=self.X * np.nan),
                     dict(n_splits=0), dict(n_repeats=0), dict(c_value=0),
                     dict(test_size=1.), dict(max_iter=0)]
        for case in bad_cases:
            with self.subTest(case=list(case)):
                with self.assertRaises(ValueError):
                    self.compute(**case)
        for y, times, names in [
            (np.zeros_like(self.y), self.times, self.names),
            (self.y, np.array([0., 0., .02]), self.names),
            (self.y, self.times, np.array(["Cz", "Cz", "Oz"]))]:
            with self.assertRaises(ValueError):
                self.core.compute_channel_attribution(self.X, y, times, names, n_splits=2, n_repeats=2)

    def test_nonconvergence_is_reported_and_counted(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            result = self.compute(max_iter=1)
        warning_count = sum(issubclass(item.category, ConvergenceWarning) for item in caught)
        self.assertGreater(warning_count, 0)
        self.assertEqual(int(result["convergence_warning_count"]), warning_count)
        self.assertEqual(result["cv_n_iter"].shape, (3, 3))
        self.assertEqual(result["full_fit_n_iter"].shape, (3,))

    def test_tie_aware_vector_auc_matches_sklearn(self):
        y = np.array([0, 0, 1, 1, 0, 1])
        scores = np.array([[0, 1, 1], [0, 1, 2], [0, 1, 2],
                           [1, 1, 0], [1, 1, 0], [1, 1, 2]], dtype=float)
        auc = self.core._binary_auc_many(y.astype(bool), scores)
        np.testing.assert_allclose(auc, [roc_auc_score(y, scores[:, t]) for t in range(3)], atol=1e-15)

    def test_single_channel_constant_feature_and_string_labels_are_supported(self):
        result = self.core.compute_channel_attribution(
            np.ones((12, 1, 1)), np.tile(["low", "high"], 6), [0.], ["Cz"],
            n_splits=2, n_repeats=2, test_size=.5)
        np.testing.assert_allclose(result["patterns"], 0.)
        np.testing.assert_allclose(result["filters"], 0.)
        np.testing.assert_allclose(result["baseline_auc"], .5)
        np.testing.assert_allclose(result["delta_auc"], 0.)


if __name__ == "__main__":
    unittest.main()
