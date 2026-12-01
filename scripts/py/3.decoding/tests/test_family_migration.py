"""Behavioral tests for the migration on top of the user's common-S1 v2 revision."""
import importlib.util
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import mne

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import utils
import common_settings as CS
from eeg_baseline import BaselineBank, attach_baseline_metadata


def load_numeric(name):
    spec = importlib.util.spec_from_file_location("family_" + name.replace(".", "_"), ROOT / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TimingCompatibilityTests(unittest.TestCase):
    def test_new_timing_audit_is_preserved_with_decoding_helpers(self):
        events = np.array([[15215, 0, 12], [15598, 0, 18], [15882, 0, 2],
                           [16434, 0, 22], [16739, 0, 28], [17131, 0, 2]])
        table = utils.build_trial_table(events, 1000, {"dot": 12}, {"line": 22},
                                        "sub18", 1, "recording")
        self.assertAlmostEqual(table.loc[0, "s1_duration_s"], .383)
        self.assertAlmostEqual(table.loc[0, "r1_to_s2_s"], .552)
        qc = utils.summarize_trial_timing(table).set_index("metric")
        self.assertTrue(qc.loc["s1_duration_s", "warning"])
        self.assertTrue(qc.loc["r1_to_s2_s", "warning"])
        self.assertFalse(qc.loc["s2_duration_s", "warning"])
        events[1, 2] = 28
        with self.assertRaisesRegex(ValueError, "S1 offset"):
            utils.build_trial_table(events, 1000, {"dot": 12}, {"line": 22},
                                    "sub18", 1, "recording")


class SelectedDataTests(unittest.TestCase):
    def write_epochs(self, root, session, ids=(0, 2), n_trials=3):
        subject = root / "sub18"
        subject.mkdir(exist_ok=True)
        keys = [f"sub18_sess{session}_{i}" for i in ids]
        metadata = pd.DataFrame(dict(trial_id=ids, trial_key=keys, n_trials=n_trials,
                                     recording=f"sub18_sess{session}"))
        data = np.ones((len(ids), 1, 151)) * 3e-6
        epochs = mne.EpochsArray(data, mne.create_info(["Cz"], 100, "eeg"),
                                tmin=-1.2, metadata=metadata, verbose=False)
        bank = BaselineBank(tuple(keys), ("Cz",), np.ones((len(ids), 1)) * 1e-6,
                            (-1.2, 0), 100, 121)
        epochs = attach_baseline_metadata(epochs, bank)
        epochs.save(subject / f"clean_epochs_response1_ICA_sess{session}.fif",
                    overwrite=True, verbose=False)

    def test_selected_lock_aligns_by_trial_id_and_uses_new_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_epochs(root, 1)
            self.write_epochs(root, 2)
            blocks = [pd.DataFrame({"acc2": [0, 0, 1], "trial": [1, 2, 3]}) for _ in range(2)]
            request = utils.resolve_decoding_request("sub18", "r1", "acc2", "sliding")
            epochs, behavior = utils.read_selected_session_epochs(
                root / "sub18", request, blocks, ["sess1", "sess2"])
            self.assertEqual(behavior["_epoch_trial_id"].tolist(), [0, 2, 0, 2])
            self.assertEqual(behavior["acc2"].tolist(), [0, 1, 0, 1])
            np.testing.assert_allclose(epochs.get_data(), 2e-6, atol=1e-12)
            self.assertAlmostEqual(epochs.times[0], -.5)
            self.assertAlmostEqual(epochs.times[-1], .3)

    def test_per_session_count_mismatch_is_not_hidden_by_total(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_epochs(root, 1, ids=(0, 1), n_trials=2)
            request = utils.resolve_decoding_request("sub18", "r1", "acc1", "sliding")
            with self.assertRaisesRegex(utils.TrialAlignmentError, "n_trials"):
                utils.read_selected_session_epochs(root / "sub18", request,
                    [pd.DataFrame({"acc1": [0, 1, 1]})], ["sess1"])

    def test_accuracy_does_not_read_fit_or_other_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_epochs(root, 1)
            behavior = root / "behavior.txt"
            pd.DataFrame({"id": [18]*3, "id_sess": ["18_1"]*3,
                          "acc2": [0, 0, 1]}).to_csv(behavior, sep=";", index=False)
            request = utils.resolve_decoding_request("sub18", "r1", "acc2", "sliding")
            with patch.object(CS, "CLEAN_EEG_ROOT", str(root)), patch.object(
                    utils, "read_fit_par", side_effect=AssertionError("fit_par must not be read")):
                loaded = utils.load_selected_subject("sub18", request, behavior,
                                                      root / "does_not_exist.txt")
            self.assertIsNone(loaded["w1"])
            self.assertEqual(loaded["beh_aligned"]["acc2"].tolist(), [0, 1])

    def test_reordered_behavior_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_epochs(root, 1)
            request = utils.resolve_decoding_request("sub18", "r1", "acc1", "sliding")
            with self.assertRaisesRegex(utils.TrialAlignmentError, "reordered"):
                utils.read_selected_session_epochs(root / "sub18", request,
                    [pd.DataFrame({"block": [1]*3, "trial": [3, 1, 2]})], ["sess1"])


class ConsumerTests(unittest.TestCase):
    def test_specialized_duplicate_subject_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("first", "copy"):
                path = root / folder / "sub18_confidence_conditioned_auc.npz"
                path.parent.mkdir()
                np.savez(path, subject="sub18")
            files, rejected = utils.discover_specialized_results(root, "confidence_conditioned_auc")
            self.assertEqual(files, [])
            self.assertIn("duplicate", rejected["sub18"])

    def test_specialized_metadata_does_not_mix_schemas(self):
        payload = dict(preprocessing_schema=CS.PREPROCESSING_SCHEMA, baseline=[-1.2, 0],
                       crop_r1=[-.5,.3], crop_s2=[-.42,.3], resample_hz=100,
                       n_splits=100, test_size=.2, random_state=12345, metric="r2")
        expected = utils.specialized_metadata(payload, ("metric",))
        changed = {**payload, "resample_hz": 200}
        self.assertFalse(utils.matching_metadata(expected, utils.specialized_metadata(changed, ("metric",))))
        with self.assertRaisesRegex(ValueError, "schema"):
            utils.specialized_metadata({**payload, "preprocessing_schema": "old"}, ("metric",))

    def test_standard_filename_metadata_subject_disagreement_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub18_r1_acc2_sliding_scores.npz"
            np.savez(path, sub="sub19", load_data="r1", decode_type="acc2", decode_method="sliding")
            files, rejected = utils.discover_standard_results(tmp, "r1", "acc2", "sliding", "scores")
            self.assertEqual(files, [])
            self.assertIn("sub18", rejected)


class SelectedEntrypointIntegrationTests(unittest.TestCase):
    # Reuse only the synthetic FIF fixture; run the actual entrypoints with fitting stubbed.
    write_epochs = SelectedDataTests.write_epochs
    def test_1_and_3_save_only_requested_accuracy_result(self):
        for name, result_folder in (
            ("1.0.decoding.py", "full_task1_and_carryover_decoding"),
            ("3.0.server_single_subject_decoding_all.py", "decoding_idsess"),
        ):
            module = load_numeric(name)
            with self.subTest(script=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.write_epochs(root, 1)
                behavior_path = root / "behavior.txt"
                pd.DataFrame({"id": [18]*3, "id_sess": ["18_1"]*3,
                              "acc2": [0, 0, 1]}).to_csv(behavior_path, sep=";", index=False)

                def score(**kwargs):
                    values = np.full((2, len(kwargs["times"])), .6)
                    np.testing.assert_array_equal(kwargs["y"], [0, 1])
                    return dict(scores=values, scores_mean=values.mean(0),
                                scores_sem=values.std(0), times=kwargs["times"])

                from contextlib import ExitStack
                with ExitStack() as stack:
                    for key, value in dict(CLEAN_EEG_ROOT=str(root), BEHAVIOR_DIR=str(root),
                            BEHAVIOR_FILENAME="behavior.txt", RESULTS_ROOT=str(root / "results"),
                            FIGURES_ROOT=str(root / "figures")).items():
                        stack.enter_context(patch.object(CS, key, value))
                    stack.enter_context(patch.object(sys, "argv", [name, "--load-data", "r1", "--decode-type", "acc2"]))
                    stack.enter_context(patch.object(utils, "read_fit_par", side_effect=AssertionError("unneeded fit")))
                    if name.startswith("1."):
                        stack.enter_context(patch.object(module, "BEHAVIOR_PATH", str(behavior_path)))
                        stack.enter_context(patch.object(module, "run_sliding_decoding",
                            side_effect=lambda **kwargs: score(**kwargs)["scores"]))
                    else:
                        stack.enter_context(patch.object(utils, "run_sliding_decoding_core", side_effect=score))
                        stack.enter_context(patch.object(utils, "plot_sliding_auc_with_sem"))
                        stack.enter_context(patch.object(module, "run_pattern_condition", return_value=(None, "skipped", "test")))
                    module.main()
                files = list((root / "results" / result_folder).rglob("*_scores.npz"))
                self.assertEqual(len(files), 1)
                self.assertEqual(files[0].name, "sub18_r1_acc2_sliding_scores.npz")
                with np.load(files[0]) as result:
                    self.assertEqual(result["label_definition"].item(), "acc2")
                    self.assertEqual(result["preprocessing_schema"].item(), CS.PREPROCESSING_SCHEMA)

    def test_8_uses_acc2_when_acc1_is_missing_and_fit_is_absent(self):
        module = load_numeric("8.0.server_single_subject_decoding_session_compare.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for session in (1, 2):
                self.write_epochs(root, session)
            rows = []
            for session in (1, 2):
                for trial in (1, 2, 3):
                    for decision in (1, 2):
                        rows.append(dict(id=18, session=session, id_sess=f"18_{session}",
                                         block=1, trial=trial, decision=decision, task="test",
                                         acc=np.nan if decision == 1 else int(trial == 3), s=.2))
            path = root / "data_nu.txt"
            pd.DataFrame(rows).to_csv(path, sep=";", index=False)
            args = module.build_arg_parser().parse_args(
                ["--load-data", "r1", "--decode-type", "acc2", "--session-set", "early",
                 "--behavior-path", str(path)])
            args.request = utils.resolve_decoding_request("sub18", "r1", "acc2", "sliding")
            def fit(**kwargs):
                np.testing.assert_array_equal(kwargs["y"], [0, 1, 0, 1])
                times = kwargs["times"]
                return dict(status="ok", scores=np.full((2,len(times)), .6),
                            scores_mean=np.full(len(times),.6), scores_sem=np.zeros(len(times)), times=times)
            with patch.object(module, "EEG_ROOT", root), patch.object(module, "RESULT_ROOT", root / "results"), patch.object(
                    module, "FIGURE_ROOT", root / "figures"), patch.object(module, "run_one_condition", side_effect=fit), patch.object(
                    module, "read_fit_par", side_effect=AssertionError("unneeded fit")):
                module.run_selected_sliding(args)
            self.assertTrue((root / "results/sub18/early/sub18_r1_acc2_sliding_early_scores.npz").is_file())


if __name__ == "__main__":
    unittest.main()
