"""Exercise the real group-analysis entrypoint with small synthetic results."""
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
spec = importlib.util.spec_from_file_location(
    "group_sliding_batch", ROOT / "5.0.group_sliding_permutation_cluster.py")
group = importlib.util.module_from_spec(spec)
spec.loader.exec_module(group)

EXPECTED = [
    "s1_acc1_sliding", "s1_acc2_sliding", "s1_w1_sliding",
    "r1_acc1_sliding", "r1_acc2_sliding", "r1_w1_sliding",
    "s2_acc1_sliding", "s2_acc2_sliding", "s2_w1_sliding",
]


class SlidingBatchTests(unittest.TestCase):
    def test_default_selection_covers_all_requested_locks_and_targets(self):
        args = group.build_arg_parser().parse_args([])
        self.assertEqual(args.load_data, ["s1", "r1", "s2"])
        self.assertEqual(args.decode_type, ["acc1", "acc2", "w1"])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.input = root / "input"
        self.results = root / "results"
        self.figures = root / "figures"
        self.results.mkdir()
        for key, value in (("RESULT_ROOT", self.results),
                           ("FIGURE_ROOT", self.figures), ("N_PERMUTATIONS", 8)):
            context = patch.object(group, key, value)
            context.start()
            self.addCleanup(context.stop)
        for condition in EXPECTED:
            lock, target, method = condition.split("_")
            for index, subject in enumerate(("sub18", "sub55", "sub56")):
                folder = self.input / subject
                folder.mkdir(parents=True, exist_ok=True)
                np.savez(folder / f"{subject}_{condition}_scores.npz",
                         sub=subject, load_data=lock, decode_type=target,
                         decode_method=method,
                         label_definition=target if target != "w1" else "abs1 < sub2.w1",
                         scores_mean=np.array([.60, .62, .64]) + index * .01,
                         times=np.array([-.01, 0., .01]), baseline=[-1.2, 0.],
                         crop=[-.5, .3], resample_hz=100., cv_description="synthetic",
                         preprocessing_schema="s1-common-mean-v2")

    def run_main(self, *options):
        with patch.object(sys, "argv", ["5.0", "--input-root", str(self.input), *options]), \
                contextlib.redirect_stdout(io.StringIO()):
            group.main()

    def test_default_writes_all_nine_conditions_and_summary(self):
        self.run_main()
        summary = pd.read_csv(self.results / "standard_sliding_summary.csv")
        self.assertEqual(summary.condition.tolist(), EXPECTED)
        self.assertEqual(summary.n_subjects.tolist(), [3] * 9)
        self.assertEqual(summary.status.tolist(), ["done"] * 9)
        for condition in EXPECTED:
            with np.load(self.results / condition / f"{condition}_group_cluster_perm.npz") as data:
                self.assertEqual(data["data"].shape, (3, 3))
            self.assertTrue((self.figures / condition / f"{condition}_group_cluster_perm.png").is_file())

    def test_explicit_single_condition_remains_supported(self):
        self.run_main("--load-data", "s2", "--decode-type", "w1")
        self.assertTrue((self.results / "s2_w1_sliding_summary.csv").is_file())
        self.assertEqual(sorted(p.name for p in self.results.iterdir() if p.is_dir()),
                         ["s2_w1_sliding"])

    def test_missing_first_condition_does_not_stop_later_conditions(self):
        for path in self.input.glob("*/sub*_s1_acc1_sliding_scores.npz"):
            path.unlink()
        with self.assertRaisesRegex(RuntimeError, "s1_acc1_sliding"):
            self.run_main()
        summary = pd.read_csv(self.results / "standard_sliding_summary.csv")
        self.assertEqual(summary.condition.tolist(), EXPECTED)
        self.assertEqual(summary.status.tolist(), ["error"] + ["done"] * 8)
        self.assertTrue((self.results / "s2_w1_sliding_summary.csv").is_file())


if __name__ == "__main__":
    unittest.main()
