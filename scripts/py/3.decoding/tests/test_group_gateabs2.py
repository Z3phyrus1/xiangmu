"""Real NPZ/plot integration tests for the group analysis paired with 19.0."""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import utils

SCRIPT = ROOT / "20.0.group_sliding_gateabs2_permutation_cluster.py"
CONDITIONS = [f"{lock}_{target}_sliding_gateabs2"
              for lock in ("s1", "r1", "s2") for target in ("acc1", "acc2", "w1")]


class GateGroupTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SCRIPT.is_file(), "Missing group-analysis entrypoint for 19.0")
        spec = importlib.util.spec_from_file_location("gate_group_test", SCRIPT)
        self.group = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.group)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / "input"
        self.results = self.root / "results"
        self.figures = self.root / "figures"
        for name, value in (("RESULT_ROOT", self.results), ("FIGURE_ROOT", self.figures),
                            ("N_PERMUTATIONS", 8)):
            patcher = patch.object(self.group, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write(self, subject, lock="r1", target="acc1", suffix="gateabs2_scores",
              omit_fields=(), **metadata):
        path = self.input / subject / f"{subject}_{lock}_{target}_sliding_{suffix}.npz"
        request = utils.resolve_decoding_request(subject, lock, target, "sliding")
        for field in omit_fields:
            request.pop(field, None)
        # Same writer and fields as the actual 19.0 producer, no mock reader.
        utils.save_standard_sliding_npz(path, {
            "scores_mean": metadata.pop("scores_mean", np.array([.60, .63, .65]) + int(subject[3:]) * .0001),
            "scores_raw": np.ones((100, 3)) * .6,
            "scores_sem": np.zeros(3), "times": metadata.pop("times", np.array([-.01, 0., .01])),
        }, request, {"cv_description": "synthetic repeated CV", "gate_rule": "keep trials with abs2 > 1",
                     "n_trials_before_gate": 200, "n_trials_after_gate": 100, **metadata})
        return path

    def run_main(self, *options):
        with contextlib.redirect_stdout(io.StringIO()):
            self.group.main(["--input-root", str(self.input), *options])

    def test_default_analyzes_nine_conditions_using_subject_means(self):
        for lock in ("s1", "r1", "s2"):
            for target in ("acc1", "acc2", "w1"):
                for subject in ("sub18", "sub55", "sub56"):
                    self.write(subject, lock, target)
        self.run_main()
        summary = pd.read_csv(self.results / "gateabs2_sliding_summary.csv")
        self.assertEqual(summary.condition.tolist(), CONDITIONS)
        self.assertEqual(summary.n_subjects.tolist(), [3] * 9)
        for condition in CONDITIONS:
            with np.load(self.results / condition / f"{condition}_group_cluster_perm.npz") as result:
                self.assertEqual(result["data"].shape, (3, 3))
                self.assertEqual(result["gate_rule"].item(), "keep trials with abs2 > 1")
                np.testing.assert_allclose(result["data"][0], [.6018, .6318, .6518])
            self.assertTrue((self.figures / condition / f"{condition}_group_cluster_perm.png").is_file())

    def test_single_selection_ignores_ungated_and_rejects_wrong_gate(self):
        for sub in ("sub18", "sub55", "sub56"):
            self.write(sub)
        self.write("sub99", suffix="scores")
        self.write("sub98", gate_rule="keep trials with abs2 <= 1")
        self.run_main("--load-data", "r1", "--decode-type", "acc1")
        condition_dir = self.results / "r1_acc1_sliding_gateabs2"
        included = pd.read_csv(condition_dir / "included_subjects.csv")
        self.assertEqual(included.subject.tolist(), ["sub18", "sub55", "sub56"])
        skipped = pd.read_csv(condition_dir / "skipped_subjects.csv")
        self.assertEqual(skipped.subject.tolist(), ["sub98"])

    def test_duplicate_subject_and_mismatched_times_are_not_pooled(self):
        for sub in ("sub18", "sub55", "sub56"):
            self.write(sub)
        path = self.write("sub77")
        duplicate = path.parent / "copy" / path.name
        duplicate.parent.mkdir()
        duplicate.write_bytes(path.read_bytes())
        self.write("sub78", times=np.array([-.02, 0., .02]))
        data = self.group.load_group_data(self.input, "r1", "acc1")
        self.assertEqual(data["subjects"], ["sub18", "sub55", "sub56"])
        self.assertIn("sub77", data["rejected"])
        self.assertEqual([row["subject"] for row in data["skipped"]], ["sub78"])

    def test_missing_condition_writes_audit_and_continues(self):
        for sub in ("sub18", "sub55", "sub56"):
            self.write(sub, "s2")
        with self.assertRaisesRegex(RuntimeError, "s1_acc1_sliding_gateabs2"):
            self.run_main("--load-data", "s1", "s2", "--decode-type", "acc1")
        summary = pd.read_csv(self.results / "gateabs2_sliding_summary.csv")
        self.assertEqual(summary.status.tolist(), ["error", "done"])
        missing = self.results / "s1_acc1_sliding_gateabs2"
        self.assertEqual(len(pd.read_csv(missing / "included_subjects.csv")), 0)

    def test_no_clusters_still_writes_readable_csv(self):
        for subject, auc in (("sub18", .48), ("sub55", .5), ("sub56", .52)):
            self.write(subject, scores_mean=np.full(3, auc))
        self.run_main("--load-data", "r1", "--decode-type", "acc1")
        condition = "r1_acc1_sliding_gateabs2"
        clusters = pd.read_csv(self.results / condition / f"{condition}_clusters.csv")
        self.assertEqual(clusters.columns.tolist(), ["cluster_index", "cluster_p", "significant_p05",
                         "start_index", "end_index", "start_time", "end_time", "n_timepoints"])
        self.assertEqual(len(clusters), 0)

    def test_legacy_missing_schema_analyzes_nine_conditions_with_warning_audit(self):
        sources = []
        for lock in ("s1", "r1", "s2"):
            for target in ("acc1", "acc2", "w1"):
                for subject in ("sub18", "sub55", "sub56"):
                    path = self.write(subject, lock, target,
                                      omit_fields=("preprocessing_schema",))
                    sources.append((path, path.read_bytes()))
        # A missing version identifier must not turn an otherwise valid batch into n=0.
        data = self.group.load_group_data(self.input, "r1", "acc1")
        self.assertEqual(data["subjects"], ["sub18", "sub55", "sub56"])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.group.main(["--input-root", str(self.input)])
        self.assertIn("[WARN]", output.getvalue())
        self.assertIn("preprocessing_schema", output.getvalue())
        summary = pd.read_csv(self.results / "gateabs2_sliding_summary.csv")
        self.assertEqual(summary.status.tolist(), ["done"] * 9)
        self.assertEqual(summary.n_subjects.tolist(), [3] * 9)
        for condition in CONDITIONS:
            warnings = pd.read_csv(self.results / condition / "metadata_warnings.csv")
            self.assertEqual(warnings.subject.tolist(), ["sub18", "sub55", "sub56"])
            self.assertTrue(warnings.reason.str.contains("preprocessing_schema").all())
            with np.load(self.results / condition / f"{condition}_group_cluster_perm.npz") as result:
                self.assertFalse(result["preprocessing_schema_known"].item())
                self.assertEqual(result["preprocessing_schema"].item(), "")
        for path, original in sources:
            self.assertEqual(path.read_bytes(), original)

    def test_legacy_and_versioned_results_are_not_pooled(self):
        for legacy_first in (True, False):
            with self.subTest(legacy_first=legacy_first):
                self.write("sub18", omit_fields=("preprocessing_schema",) if legacy_first else ())
                self.write("sub55", omit_fields=() if legacy_first else ("preprocessing_schema",))
                data = self.group.load_group_data(self.input, "r1", "acc1")
                self.assertEqual(data["subjects"], ["sub18"])
                self.assertEqual([row["subject"] for row in data["skipped"]], ["sub55"])

    def test_legacy_still_requires_baseline_and_consistent_time_axis(self):
        self.write("sub18", omit_fields=("preprocessing_schema",))
        self.write("sub55", omit_fields=("preprocessing_schema", "baseline"))
        self.write("sub56", omit_fields=("preprocessing_schema",), times=np.array([-.02, 0., .02]))
        data = self.group.load_group_data(self.input, "r1", "acc1")
        self.assertEqual(data["subjects"], ["sub18"])
        self.assertEqual([row["subject"] for row in data["skipped"]], ["sub55", "sub56"])


if __name__ == "__main__":
    unittest.main()
