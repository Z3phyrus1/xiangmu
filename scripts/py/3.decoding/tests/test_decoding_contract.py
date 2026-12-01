import ast
import importlib.util
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


DECODING_DIR = Path(__file__).resolve().parents[1]


def load_common_settings():
    module_name = "common_settings_contract_test"
    spec = importlib.util.spec_from_file_location(
        module_name, DECODING_DIR / "common_settings.py"
    )
    module = importlib.util.module_from_spec(spec)
    previous_mne = sys.modules.get("mne")
    previous_utils = sys.modules.get("utils")
    sys.modules["mne"] = types.ModuleType("mne")
    sys.modules["utils"] = types.ModuleType("utils")
    try:
        spec.loader.exec_module(module)
    finally:
        if previous_mne is None:
            sys.modules.pop("mne", None)
        else:
            sys.modules["mne"] = previous_mne
        if previous_utils is None:
            sys.modules.pop("utils", None)
        else:
            sys.modules["utils"] = previous_utils
    return module


def load_utils_contract(*names):
    source_path = DECODING_DIR / "utils.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8-sig"))
    selected = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
    ]
    namespace = {
        "np": np,
        "pd": pd,
        "re": __import__("re"),
        "Path": Path,
        "CS": load_common_settings(),
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), source_path, "exec"), namespace)
    return types.SimpleNamespace(**namespace)


def load_19_contract(*names):
    source_path = DECODING_DIR / "19.0.decoding_sliding_gateabs2.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8-sig"))
    selected = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    namespace = {
        "os": os,
        "np": np,
        "pd": pd,
        "re": re,
        "glob": __import__("glob").glob,
        "utils": load_utils_contract("build_decoding_core_name"),
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), source_path, "exec"), namespace)
    return types.SimpleNamespace(**namespace)


class DecodingContractTests(unittest.TestCase):
    def test_lock_configs_are_exact(self):
        cs = load_common_settings()
        self.assertEqual(cs.LOCK_CONFIGS["s1"]["epoch_pattern"], "clean_epochs_task1_ICA_*.fif")
        self.assertEqual(cs.LOCK_CONFIGS["r1"]["epoch_pattern"], "clean_epochs_response1_ICA_*.fif")
        self.assertEqual(cs.LOCK_CONFIGS["s2"]["epoch_pattern"], "clean_epochs_task2_ICA_*.fif")
        self.assertEqual(cs.LOCK_CONFIGS["s1"]["baseline"], (-1.2, 0))
        self.assertEqual(cs.LOCK_CONFIGS["s1"]["crop"], (-0.5, 0.3))
        self.assertEqual(cs.LOCK_CONFIGS["s2"]["baseline"], (-1.2, 0.0))
        self.assertEqual(cs.LOCK_CONFIGS["s2"]["crop"], (-0.42, 0.3))
        self.assertEqual(cs.LOCK_CONFIGS["s2"]["resample_hz"], 100)

    def test_request_name_and_accuracy_label_mapping(self):
        utils = load_utils_contract(
            "get_behavior_binary_label",
            "get_behavior_accuracy_label",
            "make_confidence_label",
            "resolve_decoding_request",
            "build_decoding_core_name",
            "select_sliding_label",
        )
        behavior = pd.DataFrame(
            {"acc1": [0, 1], "acc2": [1, 0], "abs1": [0.2, 0.8]}
        )
        for lock, expected, column in (
            ("s1", [0, 1], "acc1"),
            ("r1", [0, 1], "acc1"),
            ("s2", [1, 0], "acc2"),
        ):
            request = utils.resolve_decoding_request("sub18", lock, "acc", "sliding")
            y, rule = utils.select_sliding_label(behavior, request, None)
            self.assertEqual(y.tolist(), expected)
            self.assertEqual(rule, column)
        self.assertEqual(
            utils.build_decoding_core_name("sub18", "r1", "acc", "sliding"),
            "sub18_r1_acc_sliding",
        )

    def test_explicit_accuracy_targets_are_independent_of_epoch_lock(self):
        """Changing the lock must not silently change an explicit acc1/acc2 target."""
        utils = load_utils_contract(
            "get_behavior_binary_label",
            "get_behavior_accuracy_label",
            "make_confidence_label",
            "resolve_decoding_request",
            "build_decoding_core_name",
            "select_sliding_label",
        )
        behavior = pd.DataFrame(
            {"acc1": [0, 1, 1], "acc2": [1, 0, 1], "abs1": [0.2, 0.8, 0.4]}
        )

        for lock in ("s1", "r1", "s2"):
            for target, expected in (("acc1", [0, 1, 1]), ("acc2", [1, 0, 1])):
                with self.subTest(lock=lock, target=target):
                    request = utils.resolve_decoding_request(
                        "sub18", lock, target, "sliding"
                    )
                    y, rule = utils.select_sliding_label(behavior, request, None)
                    self.assertEqual(y.tolist(), expected)
                    self.assertEqual(rule, target)
                    self.assertEqual(request["label_definition"], target)
                    self.assertEqual(request["accuracy_column"], target)

        self.assertEqual(
            utils.build_decoding_core_name("sub18", "r1", "acc2", "sliding"),
            "sub18_r1_acc2_sliding",
        )

    def test_selected_preprocessing_outputs_are_unique_per_job(self):
        """Parallel lock/target jobs must not overwrite subject-only diagnostics."""
        script = load_19_contract("build_preprocessing_output_paths")
        request = {
            "load_data": "s2",
            "decode_type": "acc1",
            "decode_method": "sliding",
        }
        alignment, behavior = script.build_preprocessing_output_paths(
            "results", "sub18", request, "gateabs2"
        )
        self.assertEqual(
            alignment,
            os.path.join(
                "results",
                "sub18_s2_acc1_sliding_gateabs2_preprocessing_alignment_report.txt",
            ),
        )
        self.assertEqual(
            behavior,
            os.path.join(
                "results",
                "sub18_s2_acc1_sliding_gateabs2_preprocessing_behavior.csv",
            ),
        )

        legacy_alignment, legacy_behavior = script.build_preprocessing_output_paths(
            "results", "sub18", None, "gateabs2"
        )
        self.assertEqual(
            legacy_alignment,
            os.path.join(
                "results", "sub18_alignment_report_task1_task2_confidence.txt"
            ),
        )
        self.assertEqual(
            legacy_behavior,
            os.path.join(
                "results",
                "sub18_behavior_used_for_task1_task2_confidence_abs2_gt1.csv",
            ),
        )

    def test_selected_epoch_discovery_does_not_require_other_locks(self):
        script = load_19_contract(
            "file_has_exact_session",
            "select_files_by_sessions",
            "discover_selected_epoch_files",
        )
        request = {
            "load_data": "r1",
            "epoch_pattern": "clean_epochs_response1_ICA_*.fif",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = []
            for session in ("sess1", "sess2"):
                path = root / f"clean_epochs_response1_ICA_{session}.fif"
                path.touch()
                expected.append(str(path))
            self.assertEqual(
                script.discover_selected_epoch_files(
                    root, request, ["sess1", "sess2"]
                ),
                expected,
            )

    def test_selected_session_lengths_reject_cross_session_compensation(self):
        script = load_19_contract("validate_selected_session_lengths")
        behavior = pd.DataFrame(
            {"id_sess": ["sub18_1", "sub18_1", "sub18_2", "sub18_2"]}
        )
        epochs_by_session = [range(1), range(3)]
        with self.assertRaisesRegex(RuntimeError, "sub18_1"):
            script.validate_selected_session_lengths(
                behavior,
                ["sub18_1", "sub18_2"],
                epochs_by_session,
            )

    def test_selected_abs2_filter_uses_identical_trial_indices(self):
        script = load_19_contract("filter_selected_trials_by_abs2")

        class FakeEpochs:
            def __init__(self, trial_ids):
                self.trial_ids = np.asarray(trial_ids)

            def __len__(self):
                return len(self.trial_ids)

            def __getitem__(self, indices):
                return FakeEpochs(self.trial_ids[indices])

        behavior = pd.DataFrame(
            {"trial": [10, 11, 12, 13], "abs2": [0.2, 1.1, 2.0, 1.0]}
        )
        filtered_behavior, filtered_epochs, keep_indices = (
            script.filter_selected_trials_by_abs2(
                behavior, FakeEpochs([10, 11, 12, 13]), threshold=1.0
            )
        )
        self.assertEqual(keep_indices.tolist(), [1, 2])
        self.assertEqual(filtered_behavior["trial"].tolist(), [11, 12])
        self.assertEqual(filtered_epochs.trial_ids.tolist(), [11, 12])

    def test_requested_subject_runs_only_the_selected_lock_without_w1_for_accuracy(self):
        script = load_19_contract(
            "file_has_exact_session",
            "select_files_by_sessions",
            "discover_selected_epoch_files",
            "validate_selected_session_lengths",
            "read_selected_epochs_by_session",
            "filter_selected_trials_by_abs2",
            "get_behavior_sessions_for_subject",
            "get_behavior_blocks_by_sessions",
            "id_sess_to_eeg_sess",
            "behavior_sessions_to_eeg_sessions",
            "get_selection_array",
            "build_preprocessing_output_paths",
            "save_selected_preprocessing_report",
            "run_requested_subject",
        )

        class FakeEpochs:
            def __init__(self, trial_ids):
                self.trial_ids = np.asarray(trial_ids)
                self.selection = self.trial_ids.copy()
                self.times = np.asarray([0.0, 0.01])

            def __len__(self):
                return len(self.trial_ids)

            def __getitem__(self, indices):
                return FakeEpochs(self.trial_ids[indices])

            def apply_baseline(self, baseline):
                return self

            def crop(self, tmin, tmax):
                return self

            def resample(self, sfreq):
                return self

        class FakeMNE:
            @staticmethod
            def read_epochs(path, verbose=False):
                session = 1 if "sess1" in str(path) else 2
                return FakeEpochs([10, 11] if session == 1 else [12, 13])

            @staticmethod
            def concatenate_epochs(items):
                return FakeEpochs(
                    np.concatenate([item.trial_ids for item in items])
                )

        behavior = pd.DataFrame(
            {
                "id": [18, 18, 18, 18],
                "id_sess": ["sub18_1", "sub18_1", "sub18_2", "sub18_2"],
                "trial": [10, 11, 12, 13],
                "abs2": [2.0, 0.2, 1.5, 0.1],
                "acc2": [0, 1, 1, 0],
            }
        )
        request = {
            "sub": "sub18",
            "load_data": "r1",
            "decode_type": "acc2",
            "decode_method": "sliding",
            "epoch_pattern": "clean_epochs_response1_ICA_*.fif",
            "baseline": (-1.2, 0),
            "crop": (-0.5, 0.3),
            "resample_hz": 100,
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subject_dir = root / "sub18"
            subject_dir.mkdir()
            for session in ("sess1", "sess2"):
                (subject_dir / f"clean_epochs_response1_ICA_{session}.fif").touch()
            results_dir = root / "results"
            figures_dir = root / "figures"
            results_dir.mkdir()
            figures_dir.mkdir()

            runner = script.run_requested_subject
            runner.__globals__["mne"] = FakeMNE
            # This orchestration test substitutes the file I/O boundary. Actual
            # common-S1 arithmetic and FIF behavior are tested in the v2 suite.
            runner.__globals__["utils"].read_epochs_checked = FakeMNE.read_epochs
            runner.__globals__["utils"].apply_analysis_baseline = (
                lambda ep, baseline: ep.apply_baseline(baseline)
            )

            def finish_selected(**kwargs):
                epochs = kwargs["epochs_by_lock"]["r1"]
                return {
                    "locks": tuple(kwargs["epochs_by_lock"]),
                    "epoch_trials": epochs.trial_ids.tolist(),
                    "behavior_trials": kwargs["beh_aligned"]["trial"].tolist(),
                    "has_w1": "w1" in kwargs["beh_aligned"].columns,
                }

            runner.__globals__["run_selected_sliding"] = finish_selected
            result = runner(
                subject="sub18",
                subject_dir=subject_dir,
                df_pred=behavior,
                df_fit_par=None,
                request=request,
                n_jobs=4,
                result_suffix="gateabs2",
                results_dir=results_dir,
                figures_dir=figures_dir,
            )

            self.assertEqual(result["locks"], ("r1",))
            self.assertEqual(result["epoch_trials"], [10, 12])
            self.assertEqual(result["behavior_trials"], [10, 12])
            self.assertFalse(result["has_w1"])

    def test_only_w1_target_requires_a_fitted_threshold(self):
        script = load_19_contract("resolve_requested_w1")
        accuracy_request = {"decode_type": "acc2"}
        self.assertIsNone(
            script.resolve_requested_w1(
                pd.DataFrame({"acc2": [0, 1]}), accuracy_request
            )
        )

        confidence_request = {"decode_type": "w1"}
        self.assertEqual(
            script.resolve_requested_w1(
                pd.DataFrame({"w1": [0.75, 0.75]}), confidence_request
            ),
            0.75,
        )

    def test_w1_rule_and_undefined_c(self):
        utils = load_utils_contract(
            "get_behavior_binary_label",
            "get_behavior_accuracy_label",
            "make_confidence_label",
            "resolve_decoding_request",
            "select_sliding_label",
        )
        behavior = pd.DataFrame(
            {"acc1": [0, 1], "acc2": [1, 0], "abs1": [0.2, 0.8]}
        )
        request = utils.resolve_decoding_request("sub18", "r1", "w1", "sliding")
        y, rule = utils.select_sliding_label(behavior, request, 0.5)
        self.assertEqual(y.tolist(), [0, 1])
        self.assertEqual(rule, "abs1 >= sub2.w1 (w1=0.5)")
        with self.assertRaisesRegex(NotImplementedError, "尚未定义"):
            utils.resolve_decoding_request("sub18", "r1", "c", "sliding")

    def test_accuracy_labels_reject_fractional_values_before_integer_cast(self):
        """A fractional behavioral value must not be silently truncated to 0 or 1."""
        utils = load_utils_contract(
            "get_behavior_binary_label",
            "get_behavior_accuracy_label",
            "make_confidence_label",
            "resolve_decoding_request",
            "select_sliding_label",
        )
        behavior = pd.DataFrame(
            {"acc1": [0, 0.5, 1], "acc2": [1, 0, 1], "abs1": [0.2, 0.8, 0.4]}
        )
        request = utils.resolve_decoding_request(
            "sub18", "r1", "acc1", "sliding"
        )
        with self.assertRaisesRegex(RuntimeError, "非 0/1"):
            utils.select_sliding_label(behavior, request, None)

    def test_standard_npz_contains_required_metadata(self):
        utils = load_utils_contract("save_standard_sliding_npz")
        request = {
            "sub": "sub18",
            "load_data": "r1",
            "decode_type": "acc",
            "decode_method": "sliding",
            "label_definition": "acc1",
            "epoch_pattern": "clean_epochs_response1_ICA_*.fif",
            "baseline": (-1.2, 0),
            "crop": (-0.5, 0.3),
            "resample_hz": 100,
        }
        result = {
            "scores_raw": np.array([[0.5, 0.6], [0.6, 0.7]]),
            "scores_mean": np.array([0.55, 0.65]),
            "scores_sem": np.array([0.05, 0.05]),
            "times": np.array([0.0, 0.01]),
        }
        metadata = {
            "cv_description": "synthetic",
            "behavior_sessions": np.array([1, 2]),
            "eeg_sessions": np.array([2, 3]),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub18_r1_acc_sliding_scores.npz"
            utils.save_standard_sliding_npz(path, result, request, metadata)
            with np.load(path, allow_pickle=False) as saved:
                self.assertEqual(saved["sub"].item(), "sub18")
                self.assertEqual(saved["label_definition"].item(), "acc1")
                np.testing.assert_allclose(saved["scores_mean"], [0.55, 0.65])

    def test_result_discovery_rejects_duplicates_and_metadata_mismatch(self):
        utils = load_utils_contract(
            "_npz_scalar_text",
            "discover_standard_results",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("a", "b"):
                path = root / folder / "sub18_r1_acc_sliding_scores.npz"
                path.parent.mkdir()
                np.savez(
                    path,
                    sub="sub18",
                    load_data="r1",
                    decode_type="acc",
                    decode_method="sliding",
                )
            mismatch = root / "sub19_r1_acc_sliding_scores.npz"
            np.savez(
                mismatch,
                sub="sub19",
                load_data="s2",
                decode_type="acc",
                decode_method="sliding",
            )
            files, rejected = utils.discover_standard_results(
                root, "r1", "acc", "sliding", "scores"
            )
            self.assertEqual(files, [])
            self.assertIn("重复", rejected["sub18"])
            self.assertIn("load_data", rejected["sub19"])


if __name__ == "__main__":
    unittest.main()
