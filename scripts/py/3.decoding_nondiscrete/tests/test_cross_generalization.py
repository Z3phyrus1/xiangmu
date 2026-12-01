"""Cross-lock decoding must preserve trial independence and rectangular axes."""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

from joblib import Parallel, delayed
import mne
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, Ridge
from sklearn.metrics import get_scorer, roc_auc_score, r2_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class CrossGeneralizationTests(unittest.TestCase):
    def setUp(self):
        path = ROOT / "cross_generalization.py"
        self.assertTrue(path.exists(), "cross-lock functional core is not implemented")
        spec = importlib.util.spec_from_file_location("cross_core_under_test", str(path))
        self.core = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.core)
        rng = np.random.RandomState(9)
        self.y = np.tile([0, 1], 40)
        self.X_train = rng.normal(size=(80, 3, 3))
        self.X_test = rng.normal(size=(80, 3, 4))
        self.X_train[:, 0, :] += self.y[:, None] * 2.5
        self.X_test[:, 0, :] += self.y[:, None] * 2.5
        self.train_times = np.array([-.02, -.01, 0.])
        self.test_times = np.array([-.01, 0., .01, .02])
        self.estimator = make_pipeline(StandardScaler(), LogisticRegression(solver="liblinear", random_state=3))

    def decode(self, **changes):
        args = dict(X_train=self.X_train, X_test=self.X_test, y=self.y,
                    train_times=self.train_times, test_times=self.test_times,
                    estimator=self.estimator, n_splits=2, test_size=.25, random_state=3,
                    scoring="roc_auc", n_jobs=1, min_class_n=2)
        args.update(changes)
        with contextlib.redirect_stdout(io.StringIO()):
            return self.core.run_cross_decoding(**args)

    def test_audited_wrapper_keeps_classifier_and_regressor_identity_for_real_scorers(self):
        X = self.X_train[:, :, 0]
        models = ((self.estimator, self.y, 'roc_auc', 'classifier'),
                  (make_pipeline(StandardScaler(), Ridge(alpha=1.)),
                   np.linspace(-2., 2., len(self.y)), 'r2', 'regressor'))
        for estimator, y, scoring, expected_type in models:
            with self.subTest(kind=expected_type):
                wrapped = self.core._WarningAuditedEstimator(estimator)
                for candidate in (wrapped, clone(wrapped)):
                    self.assertEqual(is_classifier(candidate), expected_type == 'classifier')
                    self.assertEqual(is_regressor(candidate), expected_type == 'regressor')
                wrapped.fit(X, y)
                reference = clone(estimator).fit(X, y)
                self.assertEqual(is_classifier(wrapped), expected_type == 'classifier')
                self.assertEqual(is_regressor(wrapped), expected_type == 'regressor')
                scorer = get_scorer(scoring)
                self.assertAlmostEqual(scorer(wrapped, X, y), scorer(reference, X, y))
                # Public tag objects exist from sklearn 1.6 onward. Legacy
                # sklearn must keep working through _estimator_type as well.
                import sklearn.utils
                if hasattr(sklearn.utils, 'get_tags'):
                    self.assertEqual(sklearn.utils.get_tags(wrapped).estimator_type, expected_type)
                    self.assertEqual(sklearn.utils.get_tags(clone(wrapped)).estimator_type, expected_type)

    def test_nested_logistic_classifier_scores_with_the_same_selected_c(self):
        estimator = make_pipeline(StandardScaler(), LogisticRegressionCV(
            Cs=[.1, 1.], cv=2, penalty='l1', solver='liblinear',
            random_state=3, max_iter=1000, n_jobs=1))
        result = self.decode(estimator=estimator, n_splits=1)
        train, test = result['train_indices'][0], result['test_indices'][0]
        reference = clone(estimator).fit(self.X_train[train, :, 0], self.y[train])
        expected = roc_auc_score(self.y[test], reference.decision_function(self.X_test[test, :, 0]))
        self.assertAlmostEqual(result['scores_raw'][0, 0, 0], expected)

    def test_parallel_fitting_preserves_estimator_identity_and_convergence_warning_records(self):
        estimator = make_pipeline(StandardScaler(), LogisticRegression(
            solver='liblinear', random_state=3, max_iter=1))
        # Round-trip the real wrapper through worker processes directly. This
        # exercises serialization and scoring without MNE 1.6's Windows-only
        # progress-memmap cleanup race during parallel GeneralizingEstimator.score.
        models = Parallel(n_jobs=2)(delayed(self.core._WarningAuditedEstimator(estimator).fit)(
            self.X_train[:60, :, time], self.y[:60]) for time in range(3))
        for time, model in enumerate(models):
            self.assertTrue(is_classifier(model))
            self.assertGreater(model.convergence_warning_count_, 0)
            self.assertEqual(len(model.warning_records_), model.convergence_warning_count_)
            value = get_scorer('roc_auc')(model, self.X_test[60:, :, time], self.y[60:])
            self.assertTrue(np.isfinite(value))

    def test_rectangular_auc_matches_independent_source_fit_and_target_holdout(self):
        result = self.decode()
        self.assertEqual(result["scores_raw"].shape, (2, 3, 4))
        self.assertNotIn("diagonal_mean", result)
        cv = StratifiedShuffleSplit(n_splits=2, test_size=.25, random_state=3)
        for fold, ((train, test), actual_train, actual_test) in enumerate(zip(
                cv.split(self.X_train, self.y), result["train_indices"], result["test_indices"])):
            np.testing.assert_array_equal(train, actual_train)
            np.testing.assert_array_equal(test, actual_test)
            self.assertEqual(len(np.intersect1d(train, test)), 0)
            for i in range(3):
                model = make_pipeline(StandardScaler(), LogisticRegression(solver="liblinear", random_state=3))
                model.fit(self.X_train[train, :, i], self.y[train])
                for j in range(4):
                    expected = roc_auc_score(self.y[test], model.decision_function(self.X_test[test, :, j]))
                    self.assertAlmostEqual(result["scores_raw"][fold, i, j], expected)

    def test_target_data_never_fits_a_scaler_or_classifier(self):
        means = []
        original = StandardScaler.fit
        def observe(scaler, X, y=None, **kwargs):
            fitted = original(scaler, X, y, **kwargs)
            means.append(scaler.mean_.copy())
            return fitted
        shifted = self.X_test + 9000.
        with patch.object(StandardScaler, "fit", observe):
            result = self.decode(X_test=shifted, n_splits=1)
        self.assertEqual(len(means), 3)
        for i, mean in enumerate(means):
            np.testing.assert_allclose(mean, self.X_train[result["train_indices"][0], :, i].mean(axis=0))

    def test_r2_has_zero_reference_and_matches_real_rectangular_predictions(self):
        y = np.linspace(-2., 2., len(self.y))
        X_train = self.X_train.copy(); X_test = self.X_test.copy()
        X_train[:, 0, :] = y[:, None]
        X_test[:, 0, :] = y[:, None]
        result = self.decode(X_train=X_train, X_test=X_test, y=y,
                             estimator=make_pipeline(StandardScaler(), Ridge(alpha=1.)), scoring="r2", min_class_n=0)
        self.assertEqual(result["cv_kind"], "ShuffleSplit")
        train, test = result["train_indices"][0], result["test_indices"][0]
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.)).fit(X_train[train, :, 0], y[train])
        self.assertAlmostEqual(result["scores_raw"][0, 0, 0], r2_score(y[test], model.predict(X_test[test, :, 0])))
        self.assertGreater(result["scores_mean"].mean(), .9)

    def test_bad_inputs_and_single_class_are_rejected_before_fit(self):
        for change in (dict(X_test=self.X_test[:-1]), dict(X_test=self.X_test[:, :2]),
                       dict(test_times=self.test_times[::-1]), dict(X_train=self.X_train*np.nan),
                       dict(n_splits=0), dict(random_state=-1), dict(min_class_n=0), dict(scoring="accuracy")):
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                self.decode(**change)
        with self.assertRaises(self.core.InsufficientData):
            self.decode(y=np.zeros(len(self.y), dtype=int))

    def test_convergence_warnings_are_visible_and_audited_per_split_time(self):
        estimator = make_pipeline(StandardScaler(), LogisticRegression(solver="liblinear", max_iter=1))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            result = self.decode(estimator=estimator)
        count = sum(issubclass(item.category, ConvergenceWarning) for item in caught)
        self.assertGreater(count, 0)
        self.assertEqual(result["convergence_warning_count"], count)
        self.assertEqual(result["convergence_warning_counts"].shape, (2, 3))

    def test_copied_core_imports_from_generated_job_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            copied = Path(temp) / "generated_jobs" / "cross_generalization.py"
            copied.parent.mkdir()
            copied.write_bytes((ROOT / "cross_generalization.py").read_bytes())
            spec = importlib.util.spec_from_file_location("copied_cross_core", str(copied))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.assertEqual(module.CATEGORY, ROOT.name.split("3.decoding_", 1)[1])

    def fixture(self):
        spec = dict(family="standard", condition="s1_to_r1_acc1_all_all", lock="s1", train_lock="s1", test_lock="r1",
                    target="acc1", subset="all", session_set="all", scoring="roc_auc", chance_level=.5,
                    source="3.0.single_subject_sliding_all.py", model_kind="fixed_l1_logreg", min_class_n=2,
                    seed_offset=0, label_definition="acc1")
        epochs = lambda X,times: mne.EpochsArray(X*1e-6, mne.create_info(["Fz","Cz","Pz"],100,"eeg"),tmin=times[0],verbose=False)
        metadata = dict(baseline=[-1.2,0.],baseline_applied=True,crop=[-.02,.02],resample_hz=100,
                        preprocessing_schema="fixture-common-s1")
        loaded = dict(train_epochs=epochs(self.X_train,self.train_times),test_epochs=epochs(self.X_test,self.test_times),
                      labels=self.y.copy(), behavior=pd.DataFrame({"acc1":self.y}), trial_indices=np.arange(80),
                      trial_keys=np.array(["sess1:trial%d"%i for i in range(80)]),behavior_sessions=["79_1"],
                      eeg_sessions=["sess1"],label_definition="acc1",train_metadata=dict(metadata),test_metadata=dict(metadata),
                      metadata=dict(subset_definition="all aligned trials"))
        api = SimpleNamespace(condition_catalog=lambda *args,**kwargs:[spec],load_condition=lambda *args,**kwargs:loaded,
                              make_estimator=lambda *args,**kwargs:self.estimator,InsufficientCondition=self.core.InsufficientData)
        return spec,loaded,api

    def test_persisted_metadata_and_cache_include_both_data_and_axes(self):
        spec,loaded,api = self.fixture()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old = root/"results"/"sub79"/"standard"/"old_temporal_generalization.npz"
            old.parent.mkdir(parents=True); old.write_bytes(b"legacy preserved")
            options = dict(result_root=root/"results",figure_root=root/"figures",n_splits=2,test_size=.25)
            with patch.object(self.core,"_input_module",return_value=api),contextlib.redirect_stdout(io.StringIO()):
                first = self.core.run_subject("sub79",families=["standard"],**options)
                second = self.core.run_subject("sub79",families=["standard"],**options)
                self.assertEqual(first["done"],1); self.assertEqual(second["reused"],1)
                loaded["test_epochs"]._data[:,1,:] += .2e-6
                changed = self.core.run_subject("sub79",families=["standard"],**options)
                self.assertEqual(changed["done"],1)
                loaded["test_epochs"].shift_time(.01,relative=True)
                changed_axis = self.core.run_subject("sub79",families=["standard"],**options)
                self.assertEqual(changed_axis["done"],1)
                loaded["train_epochs"]._data[:,1,:] += .3e-6
                self.assertEqual(self.core.run_subject("sub79",families=["standard"],**options)["done"],1)
                loaded["train_epochs"].shift_time(.01,relative=True)
                self.assertEqual(self.core.run_subject("sub79",families=["standard"],**options)["done"],1)
            path = self.core.result_path(root/"results","sub79",spec)
            with np.load(path,allow_pickle=False) as saved:
                self.assertEqual(saved["schema"].item(),"functional-cross-lock-generalization-v1")
                self.assertEqual(saved["status"].item(),"done")
                self.assertEqual(saved["train_lock"].item(),"s1"); self.assertEqual(saved["test_lock"].item(),"r1")
                self.assertEqual(saved["scores_raw"].shape,(2,3,4))
                for key in ("train_input_fingerprint","test_input_fingerprint","model_json","trial_keys",
                            "train_baseline","test_baseline","train_input_metadata_json","test_input_metadata_json"):
                    self.assertIn(key,saved.files)
                self.assertNotIn("diagonal_mean",saved.files)
            self.assertEqual(old.read_bytes(),b"legacy preserved")
            self.assertTrue(list((root/"figures"/"sub79"/"standard"/"cross_lock").glob("*.png")))

    def test_failed_or_interrupted_rerun_invalidates_old_success(self):
        spec,loaded,api = self.fixture()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            opts=dict(result_root=root/"results",figure_root=root/"figures",n_splits=1,test_size=.25)
            with patch.object(self.core,"_input_module",return_value=api),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(self.core.run_subject("sub79",**opts)["done"],1)
                api.load_condition=lambda *args,**kwargs: (_ for _ in ()).throw(RuntimeError("missing aligned EEG"))
                self.assertEqual(self.core.run_subject("sub79",overwrite=True,**opts)["error"],1)
                path=self.core.result_path(root/"results","sub79",spec)
                with np.load(path,allow_pickle=False) as saved:
                    self.assertEqual(saved["status"].item(),"error"); self.assertNotIn("scores_raw",saved.files)
                self.assertFalse(path.with_suffix(".csv").exists())
                self.assertFalse(list((root/"figures").rglob("*.png")))
                api.load_condition=lambda *args,**kwargs: (_ for _ in ()).throw(KeyboardInterrupt())
                with self.assertRaises(KeyboardInterrupt):
                    self.core.run_subject("sub79",overwrite=True,**opts)
            with np.load(path,allow_pickle=False) as saved:
                self.assertEqual(saved["status"].item(),"error")


if __name__ == "__main__":
    unittest.main()
