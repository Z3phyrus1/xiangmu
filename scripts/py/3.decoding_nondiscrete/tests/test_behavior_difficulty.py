import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOLDER))
spec = importlib.util.spec_from_file_location('tested_behavior_difficulty_'+FOLDER.name, FOLDER/'behavior_difficulty.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def fixture():
    values = np.tile([.1,.4,.74,.75,.9,1.5],20)
    accuracy = np.tile([0,1,1,0,1,0],20)
    task = np.where(np.arange(len(values))%2, 'orientation', 'motion')
    ref = dict(abs1=values.tolist(), acc1=accuracy.tolist(), task1=task.tolist(),
               abs2=np.roll(values,1).tolist(),acc2=(1-accuracy).tolist())
    tests = [dict(center=c, difference=d, p_fdr=p) for c,d,p in
             zip([.25,.75,1.25,1.75,2.25,2.75], [.2,.08,-.02,-.1,-.1,-.1], [.001,.002,.8,.9,.9,.9])]
    rule = dict(schema='behavior-threshold-v1',status='ready',alpha=.05, alternative='second>first',
                tasks='pooled_trials',candidate_centers=[.25,.75,1.25,1.75,2.25,2.75],
                threshold_center=.75,test_results=tests,
                reference_trials={'sub'+str(i):{'test_sess1':copy.deepcopy(ref)} for i in range(1,9)})
    frame = pd.DataFrame(dict(id=1, id_sess='test_sess1', abs1=values, acc1=accuracy,
        abs2=np.roll(values,1),acc2=1-accuracy, task=np.where(task=='motion','M-O','O-M'),
        _epoch_trial_id=np.arange(len(values)), _epoch_trial_key=['sub1:'+str(i) for i in range(len(values))]))
    return rule,frame


class DifficultyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rule,self.frame = fixture()
        self.path = self.root/'definition.json'
        self.path.write_text(json.dumps(self.rule),encoding='utf-8')

    def test_minimum_significant_difference_not_minimum_sigma(self):
        rule,_ = m.read_rule(self.path)
        self.assertEqual(rule['threshold_center'],.75)
        self.rule['threshold_center']=.25
        self.path.write_text(json.dumps(self.rule),encoding='utf-8')
        with self.assertRaises(ValueError):
            m.read_rule(self.path)

    def test_strict_threshold_and_reference_type_validation(self):
        hard,easy=m.masks_for_behavior(self.frame,self.rule,'sub1')
        np.testing.assert_array_equal(hard,self.frame.abs1.to_numpy()<.75)
        self.assertTrue(easy[self.frame.abs1.to_numpy()==.75].all())
        self.assertTrue((hard^easy).all())
        wrong=self.frame.copy();wrong.loc[0,'task']='O-M'
        with self.assertRaisesRegex(ValueError,'type differs'):
            m.masks_for_behavior(wrong,self.rule,'sub1')
        wrong=self.frame.copy();wrong.loc[0,'abs1']=.2
        with self.assertRaises(ValueError):m.masks_for_behavior(wrong,self.rule,'sub1')

    def test_later_positive_significant_bin_after_crossing_is_ineligible(self):
        self.rule['test_results'][-1].update(difference=.001,p_fdr=.0001)
        self.path.write_text(json.dumps(self.rule),encoding='utf-8')
        rule,_=m.read_rule(self.path)
        self.assertEqual(rule['threshold_center'],.75)

    def test_single_real_cv_saves_trials_and_single_class_w1_skip(self):
        class Epochs:
            times=np.arange(80)/100-.5
            def get_data(inner):return np.random.RandomState(3).normal(size=(120,2,80))
        def load(*args,**kwargs):
            return dict(beh_aligned=self.frame.copy(),epochs=Epochs(),w1=.5)
        with patch.object(m,'ROOT',self.root),patch.object(m.CS,'DEFAULT_N_SPLITS',2),patch.object(m.utils,'load_selected_subject',side_effect=load):
            path=m.run_subject('sub1','s1','acc1',self.path,1)
            with np.load(path) as p:
                self.assertEqual(p['hard_status'].item(),'done');self.assertEqual(p['easy_status'].item(),'done')
                self.assertEqual(p['hard_scores'].shape,(2,80))
                self.assertEqual(len(p['trial_keys']),120)
                for tr,te in zip(p['hard_train_indices'],p['hard_test_indices']):
                    self.assertFalse(np.intersect1d(tr,te).size)
                    self.assertTrue((self.frame.abs1.to_numpy()[tr]<.75).all())
            path=m.run_subject('sub1','s1','w1',self.path,1)
            with np.load(path) as p:
                self.assertEqual(p['hard_status'].item(),'done');self.assertEqual(p['easy_status'].item(),'skipped')

    def write_groups(self,target='acc1'):
        h=m.read_rule(self.path)[1]
        times=np.arange(80)/100-.5
        config=json.dumps(dict(rule_sha256=h,n_splits=2,resample_hz=100,crop=[-.5,.3],lock='s1',target=target),sort_keys=True)
        for i in range(1,9):
            rng=np.random.RandomState(i)
            hard=.55+rng.normal(0,.008,80)
            easy=.52+rng.normal(0,.008,80)
            m.atomic_save(m.result_path('sub'+str(i),'s1',target,h),dict(schema=m.SCHEMA,subject='sub'+str(i),
                category=m.CATEGORY,lock='s1',target=target,rule_sha256=h,config_json=config,times=times,
                hard_status='done',easy_status='done',hard_mean=hard,easy_mean=easy,
                hard_scores=np.tile(hard,(2,1)),easy_scores=np.tile(easy,(2,1)),hard_n_trials=60,easy_n_trials=60))
        return h

    def test_paired_group_plot_and_corrupt_curve_exclusion(self):
        with patch.object(m,'ROOT',self.root):
            h=self.write_groups()
            path=m.result_path('sub8','s1','acc1',h)
            with np.load(path) as p:payload={k:p[k].copy() for k in p.files}
            payload['hard_mean']+=.01
            m.atomic_save(path,payload)
            state=m.run_group('s1','acc1',self.path,64)
            self.assertEqual(state['n_paired'],7)
            out=self.root/'results'/('group_behavior_difficulty_'+m.CATEGORY)/h[:12]/'s1_acc1_behavior_difficulty'
            with np.load(out/'group.npz') as p:
                self.assertEqual(p['hard'].shape,(7,80));self.assertEqual(p['easy'].shape,(7,80))
                self.assertEqual(p['statistical_unit'].item(),'paired subject means')
            audit=pd.read_csv(out/'subjects.csv')
            self.assertEqual(audit.loc[audit.subject=='sub8','status'].item(),'excluded')
            self.assertTrue(list((self.root/'figures').rglob('*.png')))

    def test_frozen_cohort_missing_job_blocks_group_success(self):
        with patch.object(m,'ROOT',self.root):
            h=self.write_groups()
            manifest=self.root/'manifest.json'
            manifest.write_text(json.dumps(dict(rule_sha256=h,category=m.CATEGORY,
                subjects=['sub'+str(i) for i in range(1,9)])),encoding='utf-8')
            m.result_path('sub8','s1','acc1',h).unlink()
            with self.assertRaisesRegex(ValueError,'Frozen cohort'):
                m.run_group('s1','acc1',self.path,16,manifest)
            out=self.root/'results'/('group_behavior_difficulty_'+m.CATEGORY)/h[:12]/'s1_acc1_behavior_difficulty'
            self.assertEqual(json.loads((out/'status.json').read_text())['status'],'error')
            self.assertFalse((out/'group.npz').exists())
            self.assertFalse(list((self.root/'figures').rglob('*.png')))

    def test_no_fake_w1_paired_auc(self):
        with patch.object(m,'ROOT',self.root):
            self.write_groups('w1')
            state=m.run_group('s1','w1',self.path,16)
            self.assertEqual(state['status'],'not_estimable')
            self.assertFalse(list((self.root/'figures').rglob('*.png')))

    def test_generator_freezes_rule_and_creates_python_shell_pairs(self):
        with patch.object(m,'ROOT',self.root):
            folder=self.root/'data'/('clean_'+m.CATEGORY)/'sub1'
            folder.mkdir(parents=True);(folder/'clean_epochs_task1_ICA_fixture.fif').write_bytes(b'fixture')
            jobs=m.generate_jobs(['sub1'],['s1'],['acc1','acc2'],self.path,1,job_dir=self.root/'jobs')
            self.assertEqual(len(list(jobs.glob('decode_*.py'))),2)
            self.assertEqual(len(list(jobs.glob('proc_*.sh'))),2)
            self.assertEqual((jobs/'definition.json').read_bytes(),self.path.read_bytes())
            self.assertIn('afterok:',(jobs/'submit_all.sh').read_text())
            for file in jobs.glob('*.py'):compile(file.read_text(encoding='utf-8-sig'),str(file),'exec')
            bash=Path('D:/Git/bin/bash.exe')
            if bash.is_file():
                for file in jobs.glob('*.sh'):
                    result=subprocess.run([str(bash),'-n',str(file)],capture_output=True,text=True)
                    self.assertEqual(result.returncode,0,result.stderr)
            with self.assertRaises(FileExistsError):
                m.generate_jobs(['sub1'],['s1'],['acc1'],self.path,1,job_dir=jobs)


if __name__=='__main__':unittest.main()
