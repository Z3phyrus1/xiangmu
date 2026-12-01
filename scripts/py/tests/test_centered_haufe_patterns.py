"""Synthetic checks for correctly oriented, centered sensor-space patterns."""
import importlib.util
import json
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

BASE = Path(__file__).resolve().parents[1]
ENTRIES = [('3.decoding','3.0.server_single_subject_decoding_all.py'),
           ('3.decoding_discrete','3.0.single_subject_sliding_all.py'),
           ('3.decoding_nondiscrete','3.0.single_subject_sliding_all.py')]


def load_entry(folder, filename):
    names = ('common_settings','utils','eeg_baseline','generalization')
    saved = {name:sys.modules.pop(name,None) for name in names}
    sys.path.insert(0,str(BASE/folder))
    try:
        spec = importlib.util.spec_from_file_location('centered_pattern_'+folder,BASE/folder/filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)
        for name,value in saved.items():
            sys.modules.pop(name,None)
            if value is not None:sys.modules[name]=value


class CenteredHaufeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules = [load_entry(*entry) for entry in ENTRIES]

    def data(self):
        rng = np.random.RandomState(12)
        y = np.r_[np.zeros(24,int), np.ones(12,int)]
        X = rng.normal(size=(36,3,3))*1e-6
        X[:,0,:] += y[:,None]*2e-6
        X[:,1,:] += y[:,None]*-.8e-6
        X += np.array([3e-5,-2e-5,1e-5])[None,:,None]
        return X,y

    def fit(self,module,X,y):
        return module.fit_sliding_haufe_patterns(X,y,np.array([0.,.01,.02]),
                     ['Cz','Pz','Fz'][:X.shape[1]],12345,n_jobs=1)

    def test_covariance_matches_the_configured_auc_classifier(self):
        X,y = self.data()
        for module in self.modules:
            with self.subTest(module=module.__name__):
                result = self.fit(module,X,y)
                model = module.utils.make_fixed_logreg_classifier(random_state=12345,
                    c_value=module.CS.DEFAULT_LOGREG_C,max_iter=module.CS.DEFAULT_MAX_ITER)
                model.fit(X[:,:,0],y)
                classifier = model.steps[-1][1]
                scale = model.steps[0][1].scale_
                expected = np.cov(X[:,:,0],rowvar=False) @ (classifier.coef_[0]/scale)
                np.testing.assert_allclose(result['patterns'][:,0],expected,rtol=1e-10,atol=1e-16)
                np.testing.assert_allclose(result['filters'][:,0],classifier.coef_[0]/scale)
                config = json.loads(str(result['pattern_model_json']))
                self.assertEqual(config['penalty'],'l1')
                self.assertEqual(config['class_weight'],'balanced')
                self.assertEqual(result['pattern_schema'],'centered-haufe-fixed-logreg-v2')

    def test_arbitrary_trial_mean_cannot_change_patterns(self):
        X,y = self.data()
        offset = np.array([4e-5,-8e-5,9e-5])[None,:,None]
        for module in self.modules:
            with self.subTest(module=module.__name__):
                original = self.fit(module,X,y)['patterns']
                shifted = self.fit(module,X+offset,y)['patterns']
                np.testing.assert_allclose(original,shifted,rtol=1e-9,atol=1e-15)

    def test_class_complement_reverses_signed_patterns(self):
        X,y = self.data()
        for module in self.modules:
            with self.subTest(module=module.__name__):
                original = self.fit(module,X,y)
                reverse = self.fit(module,X,1-y)
                np.testing.assert_array_equal(original['classes'],[0,1])
                np.testing.assert_allclose(original['patterns'],-reverse['patterns'],rtol=1e-3,atol=1e-10)

    def test_single_channel_keeps_two_axes_and_high_includes_equality(self):
        X,y = self.data()
        import pandas as pd
        for module in self.modules:
            with self.subTest(module=module.__name__):
                result = self.fit(module,X[:,:1,:],y)
                self.assertEqual(result['patterns'].shape,(1,3))
                labels,_ = module.utils.make_confidence_label(pd.DataFrame({'abs1':[.1,.5,.9]}),.5)
                np.testing.assert_array_equal(labels,[0,1,1])

    def reference(self,module,folder,*,wrong_threshold=False):
        import mne
        import pandas as pd
        X,y = self.data()
        epochs = mne.EpochsArray(X,mne.create_info(['Cz','Pz','Fz'],100,'eeg'),verbose=False)
        epochs.set_montage('standard_1020')
        behavior = pd.DataFrame({'abs1':np.where(y,1.5,.5),
            '_epoch_trial_key':['sub79:s1:'+str(i) for i in range(len(y))]})
        request = module.utils.resolve_decoding_request('sub79','s1','w1','sliding')
        selected,label = module.utils.select_sliding_label(behavior,request,1.)
        request['label_definition'] = label
        metadata = dict(n_trials=len(y),n_jobs=1,behavior_sessions=np.array(['79_1']),eeg_sessions=np.array(['sess1']),
            cv_description='StratifiedShuffleSplit(n_splits={}, test_size={}, random_state={})'.format(
                module.CS.DEFAULT_N_SPLITS,module.CS.DEFAULT_TEST_SIZE,module.CS.DEFAULT_RANDOM_STATE))
        suffix = '_nondiscrete' if 'nondiscrete' in module.__name__ else '_discrete' if 'discrete' in module.__name__ else ''
        core='sub79_s1_w1_sliding'
        old = dict(request,label_definition='abs1 < sub2.w1 (w1={:.6f})'.format(1.1 if wrong_threshold else 1.))
        score = folder/(core+'_scores'+suffix+'.npz')
        np.savez_compressed(score,**old,**metadata,times=epochs.times,scores_raw=np.full((module.CS.DEFAULT_N_SPLITS,3),.55))
        saved_behavior=behavior.copy();saved_behavior['decoding_label']=1-y
        saved_behavior.to_csv(folder/(core+'_behavior'+suffix+'.csv'),index=False)
        return X,selected,epochs,behavior,request,metadata,core,score,suffix

    def test_old_auc_is_preserved_and_actual_complement_is_recorded(self):
        for module in self.modules:
            with self.subTest(module=module.__name__),tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)
                X,y,epochs,behavior,request,metadata,core,score,suffix=self.reference(module,folder)
                before={p:(p.read_bytes(),p.stat().st_mtime_ns) for p in folder.iterdir()}
                with patch.object(module.utils,'run_sliding_decoding_core',side_effect=AssertionError('AUC refit forbidden')):
                    result=module.save_selected_patterns(epochs,X,y,request,metadata,str(folder),core,behavior=behavior)
                for p,expected in before.items():self.assertEqual((p.read_bytes(),p.stat().st_mtime_ns),expected)
                with np.load(folder/(core+'_patterns'+suffix+'.npz'),allow_pickle=False) as saved:
                    self.assertEqual(saved['score_label_relation'].item(),'binary_complement')
                    self.assertEqual(saved['score_trial_validation'].item(),'aligned_trial_keys_and_saved_decoding_labels')
                    self.assertEqual(saved['score_model_validation'].item(),'legacy_score_model_not_recorded')
                    self.assertEqual(saved['score_reference_sha256'].item(),hashlib.sha256(score.read_bytes()).hexdigest())
                    self.assertIn('abs1 >=',saved['label_definition'].item())
                    np.testing.assert_allclose(saved['patterns'],result['patterns'])

    def test_changed_threshold_cannot_reuse_an_old_pattern(self):
        for module in self.modules:
            with self.subTest(module=module.__name__),tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)
                X,y,epochs,behavior,request,metadata,core,score,suffix=self.reference(module,folder,wrong_threshold=True)
                old=folder/(core+'_patterns'+suffix+'.npz');old.write_bytes(b'stale wrong pattern')
                before=score.read_bytes()
                with self.assertRaisesRegex(ValueError,'threshold'):
                    module.save_selected_patterns(epochs,X,y,request,metadata,str(folder),core,behavior=behavior)
                self.assertFalse(old.exists())
                self.assertEqual(score.read_bytes(),before)

    def test_equal_trial_count_with_different_trial_order_is_rejected(self):
        for module in self.modules:
            with self.subTest(module=module.__name__),tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)
                X,y,epochs,behavior,request,metadata,core,score,suffix=self.reference(module,folder)
                behavior=behavior.iloc[::-1].reset_index(drop=True)
                with self.assertRaisesRegex(ValueError,'trial keys'):
                    module.save_selected_patterns(epochs,X,y,request,metadata,str(folder),core,behavior=behavior)


if __name__ == '__main__':
    unittest.main()
