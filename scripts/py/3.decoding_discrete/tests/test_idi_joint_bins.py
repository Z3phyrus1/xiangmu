"""Joint difficulty bins and subject-grouped regression must preserve sampling units."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
def load(name):
    spec=importlib.util.spec_from_file_location("joint_"+name[:4].replace(".","_"),str(ROOT/name))
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module

class JointBinTests(unittest.TestCase):
    def setUp(self):
        self.subject=load("32.0.server_single_subject_idi_c.py")

    def test_edges_follow_r_cut_and_keep_all_twenty_five_pairs(self):
        values=np.array([0,.5,1,1.5,2,2.49,2.5])
        bins=self.subject.absolute_difficulty_bins(values)
        np.testing.assert_array_equal(bins,[-1,0,1,2,3,4,-1])
        a,b=np.meshgrid([.25,.75,1.25,1.75,2.25],[.25,.75,1.25,1.75,2.25],indexing="ij")
        frame=pd.DataFrame(dict(abs1=a.ravel(),abs2=b.ravel(),acc1=np.zeros(25),acc2=np.ones(25)))
        X=np.arange(25.)[:,None,None]*np.ones((25,2,3))
        result=self.subject.build_joint_bin_dataset(X,frame,sample_size=1,n_resamples=3)
        self.assertEqual(int(result["valid_bins"].sum()),25)
        np.testing.assert_allclose(result["resampled_mean_c"],1.)
        np.testing.assert_allclose(result["resampled_mean_erp"][:,0,0],np.arange(25.))
        self.assertEqual(len(set(map(tuple,result["bin_pairs"]))),25)

    def test_sparse_nonempty_bins_are_retained_with_actual_draw_counts(self):
        frame=pd.DataFrame(dict(abs1=[.2,.3,.4,.8],abs2=[.2,.3,.4,.8],acc1=[0,1,0,0],acc2=[1,1,1,1]))
        X=np.array([2.,4.,6.,100.])[:,None,None]
        result=self.subject.build_joint_bin_dataset(X,frame,sample_size=3,n_resamples=100)
        self.assertEqual(np.flatnonzero(result["valid_bins"]).tolist(),[0,6])
        self.assertEqual(result["n_trials_per_bin"][6],1)
        np.testing.assert_allclose(result["resampled_mean_erp"][0],4.)
        self.assertAlmostEqual(result["resampled_mean_c"][0],2/3)
        self.assertEqual(result["resampled_mean_c"][6],1.)
        self.assertEqual(result["actual_sample_size"][6],1)
        self.assertTrue(np.isnan(result["resampled_mean_c"][1]))
        np.testing.assert_array_equal(result["sample_indices"][6,:,0],3)
        self.assertEqual(result["sample_indices"].shape,(25,100,3))
        for draw in result["sample_indices"][0]:
            np.testing.assert_array_equal(np.sort(draw),[0,1,2])

class GroupBinTests(unittest.TestCase):
    def setUp(self):
        self.r2=load("33.0.group_idi_c_regression_R2_score.py")
        self.ev=load("34.0.group_idi_c_regression_explained_variance_score.py")

    def test_nested_cv_never_splits_one_subject_and_both_metrics_reuse_same_predictions(self):
        groups=np.repeat(["sub%d"%i for i in range(1,7)],3)
        rng=np.random.RandomState(12)
        X=rng.normal(size=(18,2,2)); y=X[:,0,0]+rng.normal(size=18)*.15
        a=self.r2.loso_ridge_timecourse(X,y,alphas=[.1,1.],inner_splits=3,groups=groups)
        b=self.ev.loso_ridge_timecourse(X,y,alphas=[.1,1.],inner_splits=3,groups=groups)
        np.testing.assert_allclose(a["y_pred_oof"],b["y_pred_oof"])
        self.assertEqual(a["y_pred_oof"].shape,(18,2))
        self.assertEqual(len(a["cv_audit"]),6)
        for fold in a["cv_audit"]:
            self.assertFalse(set(fold["train_subjects"]) & set(fold["test_subjects"]))
            self.assertEqual(len(fold["test_subjects"]),1)
            for inner in fold["inner"]:
                self.assertFalse(set(inner["train_subjects"]) & set(inner["validation_subjects"]))
                self.assertFalse(set(inner["train_subjects"]+inner["validation_subjects"]) & set(fold["test_subjects"]))

    def test_loading_stacks_valid_bins_and_does_not_count_them_as_independent_subjects(self):
        records=[]
        for i in range(1,7):
            records.append(dict(subject="sub%d"%i,resampled_mean_erp=np.ones((2,2,2))*i,
                resampled_mean_c=np.array([i*.01,i*.02]),bin_pairs=np.array([[0,0],[1,1]]),
                times=np.array([0.,.01]),ch_names=np.array(["Cz","Pz"]),n_eligible_trials=20,
                n_trials_per_bin=np.array([10,10]),path="fixture"))
        out=self.r2.stack_subject_records(records)
        self.assertEqual(out["X"].shape,(12,2,2))
        self.assertEqual(len(np.unique(out["subjects"])),6)
        self.assertEqual(out["bin_pairs"].shape,(12,2))

if __name__=="__main__":
    unittest.main()
