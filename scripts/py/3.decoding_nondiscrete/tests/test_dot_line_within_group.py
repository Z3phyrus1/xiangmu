"""Within-domain inputs must preserve held-out trials and subject-level units."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

FOLDER=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(FOLDER))
CATEGORY='nondiscrete' if FOLDER.name.endswith('_nondiscrete') else 'discrete'


def fixture(subject='sub21',lock='s1',domain='dot'):
    y=np.tile([0,1],10)
    first_session=1 if ((int(subject[3:])%2==0)==(domain=='dot'))!=(lock=='s2') else 2
    sessions=np.repeat([first_session,first_session+2],10)
    return dict(analysis_kind='dot_line_within_decoding',schema_version=1,category=CATEGORY,
        sub=subject,load_data=lock,decode_type='w1',domain=domain,decode_method='sliding',
        task_stage='task1' if lock=='s1' else 'task2',n_splits=2,test_size=.2,train_fraction=.8,
        sampling_scheme='stratified_within_domain_shuffle_split',random_state=12345,n_jobs=1,
        logreg_c=1.,penalty='l1',solver='liblinear',class_weight='balanced',max_iter=3000,
        preprocessing_schema='baseline_v2',baseline=[-.5,-.2],crop=[-.5,.3],resample_hz=100.,
        label_rule='abs1 >= subject_w1',w1=1.,ch_names=np.array(['Cz','Pz']),
        times=np.array([-.1,0.,.1,.2]),scores_test_raw=np.array([[.54,.55,.56,.57],[.56,.57,.58,.59]]),
        scores_test_mean=np.array([.55,.56,.57,.58]),y=y,abs1=np.where(y,1.,.5),
        trial_codes=np.tile([11,12] if domain=='dot' else [21,22],10),
        trial_sessions=np.array([f'sess{s}' for s in sessions]),
        trial_keys=np.array([f'{subject}:sess{s}:record{s}:{i}' for i,s in enumerate(sessions)]),
        selected_indices=np.arange(0,40,2),original_n_trials=40,
        train_indices=np.array([np.arange(16),np.arange(4,20)]),
        test_indices=np.array([np.arange(16,20),np.arange(4)]))


def write(root,subject='sub21',lock='s1',domain='dot',**changes):
    path=Path(root)/subject/f'{subject}_{lock}_w1_{domain}_sliding_scores_{CATEGORY}.npz'
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**{**fixture(subject,lock,domain),**changes})
    return path


class WithinGroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=FOLDER/'43.0.group_dot_line_within_decoding_cluster.py'
        spec=importlib.util.spec_from_file_location('within_group_'+CATEGORY,path)
        cls.m=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.m)

    def test_four_conditions_and_subject_repeat_average(self):
        with tempfile.TemporaryDirectory() as root:
            for lock in ('s1','s2'):
                for domain in ('dot','line'):
                    item=self.m.load_subject(write(root,lock=lock,domain=domain),'sub21',lock,'w1',domain)
                    np.testing.assert_allclose(item['test_curve'],[.55,.56,.57,.58])

    def test_wrong_analysis_labels_domain_and_leaking_trials_are_rejected(self):
        cases=[dict(analysis_kind='dot_line_cross_decoding'),dict(schema_version=3),
               dict(label_rule='abs1 < subject_w1'),dict(y=1-fixture()['y']),
               dict(trial_codes=np.tile([21,22],10)),dict(task_stage='task2'),
               dict(test_indices=np.array([np.arange(4),np.arange(4)])),
               dict(scores_test_mean=np.array([.1,.2,.3,.4])),dict(selected_indices=np.zeros(20,int))]
        with tempfile.TemporaryDirectory() as root:
            for changes in cases:
                with self.subTest(fields=list(changes)),self.assertRaises(ValueError):
                    self.m.load_subject(write(root,**changes),'sub21','s1','w1','dot')

    def test_group_unit_and_configuration_rejections(self):
        with tempfile.TemporaryDirectory() as root:
            for subject in ('sub21','sub22','sub25'):
                write(root,subject)
            write(root,'sub27',logreg_c=2.)
            g=self.m.collect_condition(root,'s1','w1','dot')
            self.assertEqual(g['subjects'],['sub21','sub22','sub25'])
            self.assertEqual(g['data'].shape,(3,4))
            self.assertEqual(len(g['rejected']),1)

    def test_actual_group_export_uses_one_curve_per_person(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for subject in ('sub21','sub22','sub25'):
                write(root/'input',subject)
            result=self.m.analyze_condition(root/'input',root/'results',root/'figures',
                's1','w1','dot',n_permutations=32)
            self.assertEqual(result['n_subjects'],3)
            path=root/'results/s1_w1_dot_sliding'/f's1_w1_dot_sliding_group_cluster_perm_{CATEGORY}.npz'
            with np.load(path,allow_pickle=False) as data:
                self.assertEqual(data['statistical_unit'].item(),'subject')
                self.assertEqual(data['test_subject_curves'].shape,(3,4))

    def test_joint_catalog_has_four_conditions_and_domain_filter(self):
        import sliding_category_comparison as joint
        self.assertEqual({c['key'] for c in joint.condition_catalog('dotline_within')},
            {'s1_w1_dot_sliding','s1_w1_line_sliding','s2_w1_dot_sliding','s2_w1_line_sliding'})
        self.assertEqual(joint.main('dotline_within',['--domain','line','--list-conditions']),0)

    def test_joint_within_plot_does_not_clip_high_decoding_auc(self):
        import sliding_category_comparison as joint
        import matplotlib.pyplot as plt
        group=dict(times=np.array([-.1,0.,.1,.2]),series={'auc':np.full((3,4),.8)})
        masks={'auc':{key:dict(mask=np.zeros(4,bool)) for key in ('discrete','nondiscrete','between')}}
        panels={'auc':dict(metric='ROC-AUC',reference=.5,within='cluster_greater')}
        fig=joint.plot_comparison('within-domain',group,group,masks,panels,lock='s1',auc_ylim=None)
        try:
            self.assertGreater(fig.axes[0].get_ylim()[1],.8)
            self.assertFalse(any('n=' in text.get_text() for text in fig.axes[0].get_legend().get_texts()))
        finally:
            plt.close(fig)

    def test_joint_real_archives_save_all_four_conditions_without_pickle(self):
        import sliding_category_comparison as joint
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for condition in joint.condition_catalog('dotline_within'):
                lock,domain=condition['lock'],condition['domain']
                for category,subjects in [('discrete',('sub21','sub22','sub25')),
                                          ('nondiscrete',('sub18','sub19','sub20'))]:
                    for subject in subjects:
                        values=fixture(subject,lock,domain)
                        values['category']=category
                        path=root/'results'/f'decoding_dot_line_within_{category}'/subject
                        path.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(path/f'{subject}_{lock}_w1_{domain}_sliding_scores_{category}.npz',**values)
                payload=joint.analyze_condition('dotline_within',condition,project_root=root,n_permutations=32)
                self.assertEqual(len(payload['discrete_subjects']),3)
                out=root/'results'/joint.GROUP_NAME/'dotline_within'/condition['key']
                with np.load(out/'comparison.npz',allow_pickle=False) as data:
                    for key in data.files:
                        data[key]
                self.assertTrue((root/'figures'/joint.GROUP_NAME/'dotline_within'/condition['key']/'category_comparison.png').exists())


if __name__=='__main__':
    unittest.main()
