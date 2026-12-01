"""The extracted difficulty workflow must retain scores and be group-readable."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CATEGORY = ROOT.name.split("3.decoding_", 1)[1]


def load(path):
    spec = importlib.util.spec_from_file_location("difficulty_" + path.name[:4].replace(".", "_"), path)
    module = importlib.util.module_from_spec(spec)
    with patch.object(Path, "mkdir"):
        spec.loader.exec_module(module)
    return module


class SlidingDifficultyTests(unittest.TestCase):
    def setUp(self):
        path = ROOT / "23.0.single_subject_sliding_confidence_by_difficulty.py"
        self.assertTrue(path.is_file(), "Difficulty sliding has no independent subject entry")
        self.single = load(path)
        self.group = load(ROOT / "24.0.group_sliding_confidence_by_difficulty_cluster.py")
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.payload = {"times_t1_resp": np.linspace(-.02, .01, 4),
                        "times_t2_stim": np.linspace(-.02, .01, 4),
                        "subject": "sub79", "sub2_w1": 1.}
        for prefix in ("t1_resp", "t2_stim"):
            for subset in ("all", "easy", "hard"):
                key = prefix + "_conf_" + subset
                self.payload[key + "_status"] = "done"
                self.payload[key + "_scores"] = np.array([[.52, .55, .57, .56], [.54, .56, .58, .58]])
                self.payload[key + "_scores_mean"] = self.payload[key + "_scores"].mean(axis=0)
                self.payload[key + "_scores_sem"] = np.std(self.payload[key + "_scores"], axis=0) / np.sqrt(2)

    def fake_source(self):
        def write(data, n_jobs=None):
            self.assertEqual(n_jobs, 1)
            path = self.root / ("decoding_confidence_by_difficulty_" + CATEGORY) / "sub79"
            path.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path / ("sub79_confidence_by_difficulty_scores_" + CATEGORY + ".npz"), **self.payload)
        return types.SimpleNamespace(load_subject_common=lambda *args, **kwargs: {"subject": "sub79"},
                                     run_confidence_by_difficulty=write, n_jobs=1)

    def test_empty_hard_condition_retains_original_message_and_subject_audit(self):
        path=self.root/f'sub79_confidence_by_difficulty_scores_{CATEGORY}.npz'
        np.savez_compressed(path,t1_resp_conf_hard_status='skipped',
                            t1_resp_conf_hard_message='label has only one class')
        with patch.object(self.group.utils,'discover_specialized_results',return_value=([path],{})), \
                patch.object(self.group.utils,'specialized_metadata',return_value={}):
            with self.assertRaisesRegex(RuntimeError,'label has only one class') as caught:
                self.group.load_group_data('t1_resp_conf_hard','times_t1_resp')
        rows=caught.exception.subject_audit
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['subject'],'sub79')
        self.assertIn('label has only one class',rows[0]['reason'])

    def test_main_returns_failure_if_any_condition_failed(self):
        conditions={'t1_resp_conf_all':{'title':'all'},'t1_resp_conf_hard':{'title':'hard'}}
        with patch.object(self.group,'CONDITIONS',conditions), \
                patch.object(self.group,'RESULT_ROOT',self.root), \
                patch.object(self.group,'analyze_condition',side_effect=[{'condition':'all'},RuntimeError('no valid hard')]):
            self.assertEqual(self.group.main(),1)

    def test_failed_hard_main_writes_original_subject_audit(self):
        import csv
        condition='t1_resp_conf_hard'
        error=self.group.NoValidSubjectCurvesError(condition,[
            dict(subject='sub79',file='/input/sub79.npz',reason='label has only one class')])
        with patch.object(self.group,'CONDITIONS',{condition:{'title':'hard'}}), \
                patch.object(self.group,'RESULT_ROOT',self.root), \
                patch.object(self.group,'analyze_condition',side_effect=error):
            self.assertEqual(self.group.main(),1)
        with (self.root/condition/f'skipped_subjects_{CATEGORY}.csv').open(encoding='utf-8') as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['subject'],'sub79')
        self.assertEqual(rows[0]['reason'],'label has only one class')

    def test_difficulty_workers_reach_the_decoding_core(self):
        source = self.single.source_helpers()
        data = dict(subject="sub79", X_t1_resp=np.zeros((12, 2, 4)),
                    X_t2_stim=np.zeros((12, 2, 4)), times_t1_resp=np.arange(4),
                    times_t2_stim=np.arange(4), y_conf=np.tile([0, 1], 6),
                    y_difficulty=np.repeat([0, 1], 6), w1=1., abs1_values=np.ones(12),
                    behavior_sessions=[1], keep_sessions=[1], beh_aligned=None)
        result = dict(scores=np.full((2, 4), .55), scores_mean=np.full(4, .55),
                      scores_sem=np.zeros(4), outer_cv_n_jobs=1)
        import common_settings as CS
        with patch.object(CS, "RESULTS_ROOT", str(self.root)), \
                patch.object(CS, "FIGURES_ROOT", str(self.root / "figures")), \
                patch.object(source.utils, "run_sliding_decoding_core", return_value=result) as core, \
                patch.object(source.utils, "plot_sliding_auc_with_sem"), \
                patch.object(source, "save_behavior_used"):
            source.run_confidence_by_difficulty(data, n_jobs=1)
        self.assertEqual(core.call_count, 6)
        self.assertEqual([call.kwargs["n_jobs"] for call in core.call_args_list], [1] * 6)

    def test_extraction_preserves_scores_and_adds_group_metadata(self):
        import common_settings as CS
        with patch.object(CS, "RESULTS_ROOT", str(self.root)), \
                patch.object(CS, "DEFAULT_N_SPLITS", 2), \
                patch.object(self.single, "source_helpers", return_value=self.fake_source()):
            path = self.single.run_subject("sub79", n_jobs=1)
        with np.load(path, allow_pickle=False) as saved:
            self.assertEqual(saved["preprocessing_schema"].item(), CS.PREPROCESSING_SCHEMA)
            self.assertEqual(saved["metric"].item(), "roc_auc")
            self.assertEqual(saved["difficulty_threshold"].item(), CS.DIFFICULTY_THRESHOLD)
            for key in self.group.CONDITIONS:
                np.testing.assert_array_equal(saved[key + "_scores"], self.payload[key + "_scores"])
        with patch.object(self.group, "INPUT_ROOT", path.parent.parent):
            for key, info in self.group.CONDITIONS.items():
                group = self.group.load_group_data(key, info["time_key"])
                self.assertEqual(group["subjects"], ["sub79"])

    def test_failed_rerun_cannot_leave_old_success(self):
        import common_settings as CS
        source = self.fake_source()
        with patch.object(CS, "RESULTS_ROOT", str(self.root)), \
                patch.object(self.single, "source_helpers", return_value=source):
            path = self.single.run_subject("sub79", n_jobs=1)
            def fail(*args, **kwargs):
                raise RuntimeError("missing behavior")
            source.load_subject_common = fail
            with self.assertRaises(RuntimeError):
                self.single.run_subject("sub79", n_jobs=1)
        with np.load(path, allow_pickle=False) as saved:
            for key in self.group.CONDITIONS:
                self.assertEqual(saved[key + "_status"].item(), "error")
                self.assertNotIn(key + "_scores_mean", saved.files)

    def test_group_inference_and_exports_use_auc_subject_curves(self):
        data = np.array([[.52, .54, .51, .53], [.54, .55, .53, .55], [.56, .58, .57, .59]])
        group = dict(subjects=["sub79", "sub80", "sub81"], data=data, times=np.arange(4))
        with patch.object(self.group, "N_PERMUTATIONS", 8):
            observed, _, p_values, null = self.group.run_cluster_permutation(data)
        expected = (data.mean(axis=0) - .5) / (data.std(axis=0, ddof=1) / np.sqrt(3))
        np.testing.assert_allclose(observed, expected)
        key = "t1_resp_conf_all"
        self.group.save_group_npz(key, group, observed, p_values, null, self.root)
        self.group.save_timepoint_csv(key, group, observed, self.root)
        with np.load(self.root / (key + "_group_cluster_perm_" + CATEGORY + ".npz")) as saved:
            np.testing.assert_allclose(saved["mean_auc"], data.mean(axis=0))
            self.assertEqual(saved["metric"].item(), "roc_auc")
            self.assertEqual(saved["chance"].item(), .5)
        import pandas as pd
        frame = pd.read_csv(self.root / (key + "_timepoint_T_obs_" + CATEGORY + ".csv"))
        np.testing.assert_allclose(frame["mean_auc"], data.mean(axis=0))


if __name__ == "__main__":
    unittest.main()
