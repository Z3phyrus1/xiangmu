"""Group temporal generalization uses subjects, strict schemas and 2D clusters."""
import csv
import importlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def specification(family="standard", subset="all", session_set="all"):
    return dict(family=family, condition="r1_acc1_%s_%s" % (subset, session_set),
                lock="r1", target="acc1", subset=subset, session_set=session_set,
                scoring="roc_auc", chance_level=.5, label_definition="acc1 == 1",
                source="3.0", model_kind="fixed_logreg")


def write_subject(root, subject, spec=None, mean=None, **changes):
    spec = specification() if spec is None else spec
    mean = np.array([[.6, .7, .55], [.51, .65, .6], [.5, .52, .62]]) if mean is None else np.asarray(mean)
    raw = np.stack([mean - .01, mean + .01])
    values = dict(schema="same-lock-temporal-generalization-v1", status="done", message="",
                  category="nondiscrete", subject=subject, **spec)
    values.update(preprocessing_schema="s1-common-mean-v2", baseline=np.array([-1.2, 0.]),
                  baseline_applied=True, crop=np.array([-.1, .1]), resample_hz=10.,
                  n_splits=2, test_size=.25, random_state=17,
                  model_json=json.dumps({"steps": [{"class": "LogisticRegression", "params": {"C": 1.}}]}, sort_keys=True),
                  cv_kind="StratifiedShuffleSplit", scores_raw=raw, scores_mean=mean,
                  scores_sem=np.std(raw, axis=0, ddof=1) / np.sqrt(2),
                  train_times=np.array([-.1, 0., .1]), test_times=np.array([-.1, 0., .1]),
                  labels=np.tile([0, 1], 4), trial_keys=np.array(["%s:%d" % (subject, k) for k in range(8)]),
                  trial_indices=np.arange(8), train_indices=np.array([[0, 1, 2, 3, 4, 5], [2, 3, 4, 5, 6, 7]]),
                  test_indices=np.array([[6, 7], [0, 1]]), n_trials=8)
    if spec["subset"] in ("high", "low"):
        values["subset_definition"] = "abs1 >= sub2.w1" if spec["subset"] == "high" else "abs1 < sub2.w1"
    values.update(changes)
    folder = root / subject / spec["family"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("%s_%s_temporal_generalization_nondiscrete.npz" % (subject, spec["condition"]))
    np.savez_compressed(path, **values)
    return path


class TemporalGroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.group = importlib.import_module("temporal_group")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def collect(self, spec=None, subjects=None):
        return self.group.collect_condition(self.root, specification() if spec is None else spec, subjects)

    def test_reader_uses_one_mean_matrix_per_subject_and_audits_missing(self):
        write_subject(self.root, "sub2")
        write_subject(self.root, "sub1")
        (self.root / "sub3").mkdir()
        result = self.collect()
        self.assertEqual(result["subjects"], ["sub1", "sub2"])
        self.assertEqual(result["matrices"].shape, (2, 3, 3))
        np.testing.assert_allclose(result["matrices"][0, 0], [.6, .7, .55])
        self.assertEqual(result["excluded"][0]["subject"], "sub3")
        self.assertIn("missing", result["excluded"][0]["reason"].lower())

    def test_w1_auc_keeps_explicit_legacy_and_new_fit_provenance(self):
        selected = dict(specification(), target="w1", condition="r1_w1_all_all", label_definition="abs1 >= sub2.w1")
        write_subject(self.root, "sub1", selected, label_definition="abs1 < sub2.w1")
        write_subject(self.root, "sub2", selected)
        result = self.collect(selected)
        self.assertEqual(result["subjects"], ["sub1", "sub2"])
        self.assertEqual([r["confidence_polarity"] for r in result["provenance"]], ["legacy_low_lt", "high_ge"])
        self.assertEqual(result["provenance"][0]["label_definition"], "abs1 < sub2.w1")

    def test_conditioned_reader_rejects_opposite_subset_direction(self):
        selected = specification("confidence_conditioned", "high")
        write_subject(self.root, "sub1", selected, subset_definition="abs1 < sub2.w1")
        result = self.collect(selected)
        self.assertEqual(result["subjects"], [])
        self.assertIn("confidence subset", result["excluded"][0]["reason"])

    def test_duplicate_identities_exclude_subject_instead_of_double_counting(self):
        path = write_subject(self.root, "sub1")
        shutil.copyfile(path, path.with_name("duplicate.npz"))
        result = self.collect()
        self.assertEqual(result["subjects"], [])
        self.assertIn("duplicate", result["excluded"][0]["reason"].lower())
        with self.assertRaises(ValueError):
            self.collect(subjects=["sub1", "sub1"])

    def test_corrupt_npz_is_audited_without_aborting_discovery(self):
        path = write_subject(self.root, "sub1")
        path.write_bytes(b"PK\x03\x04corrupt archive")
        result = self.collect()
        self.assertEqual(result["subjects"], [])
        self.assertEqual(result["excluded"][0]["status"], "error")

    def test_reader_rejects_unsupported_schema_identity_and_nonfinite_or_inconsistent_data(self):
        wrong_category = ("non" if self.group.CATEGORY == "discrete" else "") + "discrete"
        cases = [dict(schema="old"), dict(category=wrong_category), dict(target="acc2"),
                 dict(scores_mean=np.full((3, 3), np.nan)),
                 dict(train_times=np.array([0., 0., .1])),
                 dict(scores_mean=np.full((3, 3), .51)),
                 dict(test_indices=np.array([[0, 7], [0, 1]])),
                 dict(labels=np.ones(8)), dict(model_json="not json")]
        for index, changes in enumerate(cases, 1):
            write_subject(self.root, "sub%d" % index, **changes)
        result = self.collect()
        self.assertEqual(result["subjects"], [])
        self.assertEqual(len(result["excluded"]), len(cases))

    def test_group_metadata_mismatch_excluded_but_derived_inner_cv_may_differ(self):
        write_subject(self.root, "sub1", actual_inner_cv=5)
        write_subject(self.root, "sub2", actual_inner_cv=3)
        write_subject(self.root, "sub3", random_state=99)
        write_subject(self.root, "sub4", preprocessing_schema="other")
        write_subject(self.root, "sub5", model_json=json.dumps({"C": 2}))
        result = self.collect()
        self.assertEqual(result["subjects"], ["sub1", "sub2"])
        self.assertEqual(len(result["excluded"]), 3)

    def test_filter_threshold_mismatch_is_rejected_and_paired_definition_may_differ(self):
        write_subject(self.root, "sub1", subset_definition="all trials", difficulty_threshold=1.)
        write_subject(self.root, "sub2", subset_definition="all trials", difficulty_threshold=2.)
        result = self.collect()
        self.assertEqual(result["subjects"], ["sub1"])
        high = dict(result, metadata=dict(result["metadata"], subset_definition="high confidence"))
        paired = self.group.collect_contrast(high, result, "difference")
        self.assertEqual(paired["subjects"], ["sub1"])

    def test_skipped_record_replaces_success_and_is_audited(self):
        path = write_subject(self.root, "sub1")
        np.savez_compressed(path, schema="same-lock-temporal-generalization-v1", category="nondiscrete",
                            status="skipped", reason="only one class", subject="sub1", **specification())
        result = self.collect()
        self.assertEqual(result["subjects"], [])
        self.assertIn("only one class", result["excluded"][0]["reason"])

    def test_empty_legacy_baseline_is_supported_with_explicit_flag(self):
        write_subject(self.root, "sub1", baseline=np.array([]), baseline_applied=False)
        self.assertEqual(self.collect()["subjects"], ["sub1"])
        write_subject(self.root, "sub2", baseline=np.array([]), baseline_applied=True)
        self.assertEqual(self.collect()["subjects"], ["sub1"])

    def test_256hz_non_grid_crop_preserves_actual_axes_and_accepts_precision_metadata(self):
        # MNE rounds the -0.42 crop boundary to native sample -108/256.
        times = -108. / 256. + np.arange(73) / 100.
        spec = dict(specification(), lock="s2", condition="s2_acc1_all_all")
        options = dict(spec=spec, mean=np.full((73, 73), .6), crop=np.array([-.42, .3]),
                       resample_hz=100., train_times=times, test_times=times)
        write_subject(self.root, "sub1", crop_tolerance_s=.51 / 256., **options)
        write_subject(self.root, "sub2", crop_tolerance_s=.51 / 200., **options)
        write_subject(self.root, "sub3", **options)  # Older valid v1 result: use target-grid fallback.
        result = self.collect(spec)
        self.assertEqual(result["subjects"], ["sub1", "sub2", "sub3"])
        np.testing.assert_array_equal(result["times"]["train_times"], times)
        np.testing.assert_array_equal(result["times"]["test_times"], times)

    def test_crop_tolerance_rejects_truly_outside_axes_and_honors_native_precision(self):
        for subject, start, tolerance in (("sub1", -.43, None), ("sub2", -.424875, .51 / 256.)):
            times = start + np.arange(73) / 100.
            options = dict(mean=np.full((73, 73), .6), crop=np.array([-.42, .3]),
                           resample_hz=100., train_times=times, test_times=times)
            if tolerance is not None:
                options["crop_tolerance_s"] = tolerance
            write_subject(self.root, subject, **options)
        result = self.collect()
        self.assertEqual(result["subjects"], [])
        self.assertTrue(all("outside saved crop" in row["reason"] for row in result["excluded"]))

    def test_crop_precision_must_be_finite_and_nonnegative(self):
        for subject, tolerance in (("sub1", np.nan), ("sub2", -.01)):
            write_subject(self.root, subject, crop_tolerance_s=tolerance)
        self.assertEqual(self.collect()["subjects"], [])

    def test_paired_contrasts_match_semantics_and_intersect_subject_ids(self):
        low = specification("confidence_conditioned", "low")
        high = specification("confidence_conditioned", "high")
        pairs = self.group.build_paired_contrasts([low, high])
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["positive"], high)
        self.assertEqual(pairs[0]["negative"], low)
        write_subject(self.root, "sub1", low, mean=np.full((3, 3), .55))
        write_subject(self.root, "sub2", low, mean=np.full((3, 3), .6))
        write_subject(self.root, "sub2", high, mean=np.full((3, 3), .7), random_state=117)
        write_subject(self.root, "sub3", high, mean=np.full((3, 3), .8), random_state=117)
        paired = self.group.collect_contrast(self.collect(high), self.collect(low), pairs[0]["condition"])
        self.assertEqual(paired["subjects"], ["sub2"])
        np.testing.assert_allclose(paired["matrices"], .1)
        self.assertEqual({row["subject"] for row in paired["excluded"]}, {"sub1", "sub3"})
        self.assertEqual(paired["metadata"]["chance_level"], 0.)

    def test_semantic_pairs_cover_sessions_and_difficulty_without_pairing_other_targets(self):
        specs = [specification("confidence_by_difficulty", subset) for subset in ("all", "easy", "hard")]
        specs += [specification(family, session_set=stage) for family in ("session_compare", "session_legacy") for stage in ("early", "late")]
        pairs = self.group.build_paired_contrasts(specs)
        self.assertEqual(len(pairs), 3)
        self.assertEqual({row["positive"]["subset"] for row in pairs}, {"hard", "all"})
        mismatch = dict(specs[1], target="acc2", condition="r1_acc2_easy_all")
        self.assertEqual(self.group.build_paired_contrasts([mismatch, specs[2]]), [])

    def test_pairing_rejects_different_estimator_parameters(self):
        write_subject(self.root, "sub1")
        first = self.collect()
        second = dict(first, metadata=dict(first["metadata"], model_json=json.dumps({"C": 99})))
        with self.assertRaisesRegex(ValueError, "metadata|model"):
            self.group.collect_contrast(first, second, "difference")

    def test_real_two_dimensional_cluster_and_zero_data(self):
        rng = np.random.RandomState(31)
        data = .5 + rng.normal(0, .008, size=(8, 3, 4))
        data[:, 1:, 1:3] += .15
        result = self.group.run_cluster_test(data, .5, n_permutations=64, tail=1, random_state=2)
        self.assertEqual(result["t_obs"].shape, (3, 4))
        self.assertTrue(result["significant_mask"][1:, 1:3].all())
        self.assertFalse(result["significant_mask"][0, 0])
        zeros = self.group.run_cluster_test(np.zeros((4, 2, 3)), 0., n_permutations=16, tail=0)
        self.assertFalse(zeros["significant_mask"].any())
        self.assertTrue(np.isfinite(zeros["t_obs"]).all())
        with self.assertRaises(ValueError):
            self.group.run_cluster_test(np.ones((3, 2, 2)) * np.nan, 0.)

    def test_sign_flips_with_constant_nonzero_effect_do_not_get_zero_null_mass(self):
        data = np.array([1.] * 7 + [-1.])[:, None, None]
        result = self.group.run_cluster_test(data, 0., n_permutations=256, random_state=2)
        self.assertGreater(np.max(result["h0"]), 1e6)
        self.assertTrue(np.isfinite(result["h0"]).all())

    def test_plot_keeps_training_rows_and_testing_columns_for_asymmetric_matrix(self):
        import matplotlib.pyplot as plt
        mean = np.array([[1., 2., 3.], [4., 5., 6.]])
        fig = self.group.plot_matrix(mean, np.array([-.2, .2]), np.array([-.3, 0., .3]),
                                     np.zeros((2, 3), bool), "asymmetric")
        ax = fig.axes[0]
        self.assertEqual(ax.get_xlabel(), "Testing time (s)")
        self.assertEqual(ax.get_ylabel(), "Training time (s)")
        np.testing.assert_array_equal(np.asarray(ax.collections[0].get_array()).reshape(2, 3), mean)
        plt.close(fig)

    def test_fully_significant_plot_outlines_the_matrix_perimeter(self):
        import matplotlib.pyplot as plt
        fig = self.group.plot_matrix(np.ones((2, 3)), np.array([-.2, .2]), np.array([-.3, 0., .3]),
                                     np.ones((2, 3), bool), "fully significant")
        outlines = [collection for collection in fig.axes[0].collections if hasattr(collection, "get_segments")]
        self.assertTrue(outlines)
        self.assertEqual(len(outlines[0].get_segments()), 10)
        plt.close(fig)

    def test_zero_valid_condition_still_persists_diagnostics_and_returns_error(self):
        (self.root / "sub1").mkdir()
        out, figures = self.root / "out", self.root / "figures"
        result = self.group.run_group(self.root, out, figures, specs=[specification()], n_permutations=8)
        self.assertEqual(result["exit_code"], 1)
        self.assertEqual(result["summary"][0]["status"], "no_valid_data")
        self.assertEqual(result["summary"][0]["n_subjects"], 0)
        exclusions = list(out.rglob("*excluded*.csv"))
        self.assertEqual(len(exclusions), 1)
        with exclusions[0].open(encoding="utf-8-sig", newline="") as stream:
            self.assertEqual(list(csv.DictReader(stream))[0]["subject"], "sub1")
        self.assertTrue((out / "summary_nondiscrete.csv").is_file())

    def test_invalid_global_options_are_rejected_before_any_output_write(self):
        for key, value in (("n_jobs", 0), ("n_jobs", -1), ("n_jobs", 1.5),
                           ("n_permutations", 2.5), ("min_subjects", 2.5),
                           ("random_state", -1), ("random_state", 2 ** 32)):
            out = self.root / (key + str(value))
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.group.run_group(self.root, out, self.root / "figures", specs=[specification()], **{key: value})
            self.assertFalse(out.exists())
        for options in (dict(n_jobs=0), dict(random_state=-1), dict(n_permutations=2.5)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.group.run_cluster_test(np.zeros((3, 2, 2)), 0., **options)

    def test_group_output_saves_subject_matrices_and_legitimate_insufficiency(self):
        write_subject(self.root, "sub1")
        out = self.root / "output"
        result = self.group.run_group(self.root, out, self.root / "figures", specs=[specification()], n_permutations=8)
        self.assertEqual(result["exit_code"], 0)
        self.assertEqual(result["summary"][0]["status"], "insufficient_subjects")
        bundles = list(out.rglob("*.npz"))
        self.assertEqual(len(bundles), 1)
        with np.load(bundles[0], allow_pickle=False) as saved:
            self.assertEqual(saved["subject_means"].shape, (1, 3, 3))
            self.assertEqual(saved["significant_mask"].dtype, bool)
            self.assertEqual(saved["subjects"].tolist(), ["sub1"])

    def test_empty_rerun_removes_stale_cell_csv_and_figure(self):
        path = write_subject(self.root, "sub1")
        out, figures = self.root / "out", self.root / "figures"
        self.group.run_group(self.root, out, figures, specs=[specification()], subjects=["sub1"], n_permutations=8)
        self.assertEqual(len(list(figures.rglob("*.png"))), 1)
        path.unlink()
        self.group.run_group(self.root, out, figures, specs=[specification()], subjects=["sub1"], n_permutations=8)
        self.assertEqual(list(figures.rglob("*.png")), [])
        self.assertEqual(list(out.rglob("cells_*.csv")), [])

    def test_cli_reports_no_input_and_writes_summary(self):
        # The numbered6.0 now denotes cross-lock analysis. Exercise this retained
        # historical same-lock module directly, keeping its schema test intact.
        invocation = ("import sys; sys.path.insert(0, %r); import temporal_group; "
                      "sys.exit(temporal_group.main(default_families=['standard'], "
                      "allowed_families=['standard'], summary_name='all'))") % str(ROOT)
        completed = subprocess.run([sys.executable, "-X", "utf8", '-c', invocation, "--input-root", str(self.root / "missing"),
            "--output-root", str(self.root / "out"), "--figure-root", str(self.root / "fig"),
            "--families", "standard", "--n-permutations", "8"], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 1, completed.stderr)
        self.assertTrue((self.root / "out" / "summary_all_nondiscrete.csv").is_file())


if __name__ == "__main__":
    unittest.main()
