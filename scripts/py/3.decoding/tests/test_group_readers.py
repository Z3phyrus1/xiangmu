import ast
import tempfile
import unittest
from pathlib import Path

import numpy as np


DECODING_DIR = Path(__file__).resolve().parents[1]


def load_function(filename, function_name, namespace):
    source = (DECODING_DIR / filename).read_text(encoding="utf-8-sig")
    tree = ast.parse(source)
    node = next(
        item for item in tree.body
        if isinstance(item, ast.FunctionDef) and item.name == function_name
    )
    module = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, filename, "exec"), namespace)
    return namespace[function_name]


def write_result(path, subject, session_set=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sub": subject,
        "load_data": "r1",
        "decode_type": "acc",
        "label_definition": "acc1",
        "decode_method": "sliding",
        "scores_mean": np.array([0.5, 0.6]),
        "times": np.array([0.0, 0.01]),
        "baseline": np.array([-1.2, 0.0]),
        "crop": np.array([-0.5, 0.3]),
        "resample_hz": 100,
        "cv_description": "synthetic",
        "preprocessing_schema": "s1-common-mean-v2",
    }
    if session_set is not None:
        payload["session_set"] = session_set
    np.savez(path, **payload)


class GroupReaderContractTests(unittest.TestCase):
    def test_group_sliding_uses_standard_result_contract(self):
        source = (DECODING_DIR / "5.0.group_sliding_permutation_cluster.py").read_text(
            encoding="utf-8-sig"
        )
        self.assertIn("utils.discover_standard_results", source)
        self.assertIn('bundle["scores_mean"]', source)
        self.assertIn('bundle["times"]', source)
        for name in ("included_subjects.csv", "skipped_subjects.csv", "rejected_subjects.csv"):
            self.assertIn(name, source)

    def test_session_pairing_is_exact_and_rejects_incomplete_subjects(self):
        finder = load_function(
            "9.0.group_session_compare_permutation_cluster.py",
            "find_session_pairs",
            {"Path": Path, "np": np, "subject_sort_key": lambda name: int(name[3:])},
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for session_set in ("early", "late"):
                write_result(
                    root / f"sub18_r1_acc_sliding_{session_set}_scores.npz",
                    "sub18",
                    session_set,
                )
            write_result(root / "sub19_r1_acc_sliding_early_scores.npz", "sub19", "early")
            pairs, rejected = finder(root, "r1", "acc", "sliding")
            self.assertEqual(list(pairs), ["sub18"])
            self.assertIn("sub19", rejected)

    def test_pattern_reader_uses_standard_discovery_and_cli(self):
        source = (DECODING_DIR / "12.0.group_pattern_topomaps.py").read_text(
            encoding="utf-8-sig"
        )
        self.assertIn("utils.discover_standard_results", source)
        self.assertIn('"patterns"', source)
        for option in ("--load-data", "--decode-type", "--decode-method"):
            self.assertIn(option, source)

    def test_family_launchers_are_self_contained(self):
        for filename in ("1.2.generate_jobs_decoding.py", "3.1.generate_jobs_decoding_all.py",
                         "6.1.generate_jobs_generalization_session_compare.py",
                         "8.1.generate_jobs_decoding_session_compare.py"):
            source = (DECODING_DIR / filename).read_text(encoding="utf-8")
            self.assertNotIn("slurm_job_utils", source)
            self.assertIn("eeg_baseline.py", source)
            self.assertIn("#!/bin/bash -l", source)


if __name__ == "__main__":
    unittest.main()
