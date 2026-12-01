import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mne
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location('stage_group_test', ROOT/'41.0.group_confidence_pfi_stage_topomaps.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class StageGroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load()

    def payload(self, subject, category, shift):
        core = self.m.core()
        names = np.array(['F3','F4','Cz','P3','P4'])
        info = mne.create_info(names.tolist(),100,'eeg').set_montage('standard_1020')
        rng = np.random.RandomState(int(subject[3:]))
        values = rng.normal(shift,.002,size=(2,15,30,5))
        window = np.stack([values[:,:,j*10:(j+1)*10].mean(axis=(1,2)) for j in range(3)],axis=1)[...,None]
        return dict(schema=core.SCHEMA, status='done', subject=subject, category=category,
            train_lock='s1', test_lock='s2', target='w1',label_definition='abs1 >= sub2.w1',
            source_window=[.15,.3],target_windows=core.WINDOWS,
            source_times=np.arange(15,30)/100.,target_times=np.arange(30)/100.,
            windows_stop_exclusive=True,feature_definition='channel at one S2 time; average delta AUC after cellwise PFI',
            n_splits=2,n_repeats=1,n_jobs=1,test_size=.2,random_state=12345,c_value=1.,max_iter=3000,
            model_config_json=core.json_text(dict(C=1.,penalty='l1',solver='liblinear',class_weight='balanced',
                max_iter=3000,scaler='StandardScaler',seed=12345)),
            preprocessing_json=core.json_text(dict(baseline='common S1',resample_hz=100)),
            input_sha256='1'*64,trial_keys=np.array([subject+':'+str(i) for i in range(20)]),
            labels=np.tile([0,1],10),train_indices=np.tile(np.arange(16),(2,1)),
            test_indices=np.tile(np.arange(16,20),(2,1)),
            cell_importance=values,window_repeats=window,subject_importance=window.mean(axis=(0,3)),
            baseline_auc=np.full((2,15,30),.6),ch_names=names,
            ch_pos=np.array([ch['loc'][:3] for ch in info['chs']]))

    def write(self, root, payload):
        path = self.m.core().subject_path(root,payload['subject'],payload['category'])
        self.m.core().atomic_save(path,payload)
        return path

    def test_one_sample_t_matches_scipy_and_handles_zero_fields(self):
        from scipy.stats import ttest_1samp
        values=np.random.RandomState(7).normal(.01,.02,(12,3,5))
        np.testing.assert_allclose(self.m._one_sample_t(values),
                                   ttest_1samp(values,0.,axis=0).statistic,rtol=1e-12)
        np.testing.assert_array_equal(self.m._one_sample_t(np.zeros((12,3,5))),np.zeros((3,5)))

    def test_within_positive_cluster_is_one_sided_and_negative_zero_are_not_significant(self):
        names=['F3','F4','Cz','P3','P4']
        info=mne.create_info(names,100,'eeg').set_montage('standard_1020')
        adjacency,_=mne.channels.find_ch_adjacency(info,'eeg')
        values=np.random.RandomState(2).normal(.03,.002,(12,3,5))
        positive=self.m.within_maps(values,adjacency,n_permutations=128)
        self.assertEqual(positive['tail'],1)
        self.assertEqual(positive['significant_mask'].shape,(3,5))
        self.assertTrue(positive['significant_mask'].any())
        from scipy.stats import t
        self.assertAlmostEqual(positive['threshold'],t.ppf(.95,11))
        for x in (-values,np.zeros_like(values)):
            result=self.m.within_maps(x,adjacency,n_permutations=32)
            self.assertFalse(result['significant_mask'].any())

    def test_white_rings_route_to_all_three_matching_column_masks(self):
        import matplotlib.pyplot as plt
        names=np.array(['F3','F4','Cz','P3','P4'])
        info=mne.create_info(names.tolist(),100,'eeg').set_montage('standard_1020')
        maps=np.random.RandomState(12).normal(.01,.002,(8,3,5))
        a=np.zeros((3,5),bool);b=a.copy();between=a.copy()
        a[0,0]=True;b[1,1]=True;between[2,2]=True
        original=self.m.mne.viz.plot_topomap
        seen=[]
        def capture(*args,**kwargs):
            seen.append(np.array(kwargs['mask'],copy=True))
            return original(*args,**kwargs)
        with patch.object(self.m.mne.viz,'plot_topomap',side_effect=capture):
            fig=self.m.topomap_figure(maps,maps/2,names,info,between,
                within_masks=dict(discrete=a,nondiscrete=b))
        try:
            for stage in range(3):
                for col,wanted in enumerate((a,b,between)):
                    np.testing.assert_array_equal(seen[stage*3+col],wanted[stage])
            self.assertIn('separately per contrast',fig.texts[-1].get_text())
        finally:
            plt.close(fig)

    def test_cluster_channel_labels_do_not_overlap(self):
        import matplotlib.pyplot as plt
        names=np.array(['P3','P1','P5','PO7','CPz','C2'])
        info=mne.create_info(names.tolist(),100,'eeg').set_montage('standard_1020')
        maps=np.random.RandomState(8).normal(.002,.001,(8,3,len(names)))
        mask=np.zeros((3,len(names)),bool);mask[0]=True
        fig=self.m.topomap_figure(maps,maps/2,names,info,np.zeros_like(mask),
            within_masks=dict(discrete=mask,nondiscrete=np.zeros_like(mask)))
        try:
            for dpi in (100,250):
                fig.set_dpi(dpi);fig.canvas.draw()
                renderer=fig.canvas.get_renderer()
                texts=[t for t in fig.axes[0].texts if t.get_visible() and t.get_text()]
                self.assertEqual(len(texts),6)
                boxes=[text.get_window_extent(renderer) for text in texts]
                self.assertFalse(any(a.overlaps(b) for i,a in enumerate(boxes) for b in boxes[i+1:]))
        finally:
            plt.close(fig)

    def test_new_statistics_remain_compatible_with_existing_subject_invalidation(self):
        import json
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for category,ids in [('discrete',(1,2,3)),('nondiscrete',(11,12,13))]:
                for sid in ids:
                    self.write(root/category,self.payload('sub'+str(sid),category,.02))
            out=root/'results'/self.m.GROUP_NAME;fig=root/'figures'/self.m.GROUP_NAME
            result=self.m.run_group(root/'discrete',root/'nondiscrete',out,fig,n_permutations=16)
            self.assertEqual(result['schema'],'confidence-pfi-three-stage-category-comparison-v1')
            self.assertEqual(result['statistics_schema'],self.m.STATISTICS_SCHEMA)
            self.m.core()._invalidate_group(root,'sub1')
            self.assertEqual(json.loads((out/'status.json').read_text())['status'],'stale')
            self.assertFalse((fig/'confidence_pfi_stage_comparison.png').exists())
            with np.load(out/'comparison.npz',allow_pickle=False) as archive:
                self.assertEqual(archive['status'].item(),'stale')
                self.assertEqual(archive['statistics_schema'].item(),self.m.STATISTICS_SCHEMA)
                self.assertIn('discrete_within_significant_mask',archive.files)

    def test_loader_rejects_bad_category_means_and_partitions(self):
        with tempfile.TemporaryDirectory() as name:
            p = self.payload('sub1','discrete',.03)
            for change in (dict(category='nondiscrete'),dict(subject_importance=np.zeros((3,5))),
                           dict(test_indices=np.tile([0,1,2,3],(2,1)))):
                with self.subTest(change=list(change)):
                    path=self.write(name,{**p,**change,'category':'discrete'})
                    # Identity mismatch must be inside the archive at the expected path.
                    self.m.core().atomic_save(path,{**p,**change})
                    with self.assertRaises(ValueError):
                        self.m.load_subject(path,'discrete','sub1')

    def test_legacy_auc_pfi_keeps_values_and_original_label_provenance(self):
        with tempfile.TemporaryDirectory() as name:
            p = self.payload('sub1', 'discrete', .03)
            p['label_definition'] = 'abs1 < sub2.w1'
            item = self.m.load_subject(self.write(name, p), 'discrete', 'sub1')
            np.testing.assert_array_equal(item['maps'], p['subject_importance'])
            self.assertEqual(item['label_definition'], 'abs1 < sub2.w1')
            self.assertEqual(item['confidence_polarity'], 'legacy_low_lt')

    def test_loader_averages_baseline_cv_source_and_each_target_stage(self):
        with tempfile.TemporaryDirectory() as name:
            payload=self.payload('sub1','discrete',.03)
            baseline=np.repeat(np.array([.40,.50,.60]),10)[None,None,:]
            baseline=np.broadcast_to(baseline,(2,15,30)).copy()
            baseline[1]+=.10
            baseline[:,10:]+=.03
            baseline[:,:,5::10]+=.10
            payload['baseline_auc']=baseline
            item=self.m.load_subject(self.write(name,payload),'discrete','sub1')
            # CV contributes .05; five source rows contribute .01;
            # one target sample per stage contributes .01.
            np.testing.assert_allclose(item['stage_roc_auc'],[.47,.57,.67],rtol=0,atol=1e-12)

    def test_baseline_exports_use_subject_means_and_sample_sd(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            stage_values={
                'discrete':[[.4,.5,.6],[.5,.6,.7],[.6,.7,.8]],
                'nondiscrete':[[.5,.6,.7],[.55,.65,.75],[.6,.7,.8]],
            }
            expected_maps={}
            for category,ids in [('discrete',[1,2,3]),('nondiscrete',[11,12,13])]:
                expected_maps[category]=[]
                for sid,values in zip(ids,stage_values[category]):
                    payload=self.payload('sub'+str(sid),category,.03 if category=='discrete' else .01)
                    payload['baseline_auc']=np.broadcast_to(np.repeat(values,10),(2,15,30)).copy()
                    expected_maps[category].append(payload['subject_importance'])
                    self.write(root/category,payload)
            result=self.m.run_group(root/'discrete',root/'nondiscrete',root/'out',root/'fig',n_permutations=16)
            for category in ('discrete','nondiscrete'):
                np.testing.assert_allclose(result[category+'_stage_roc_auc'],stage_values[category])
                np.testing.assert_array_equal(result[category+'_maps'],expected_maps[category])
            summary=pd.read_csv(root/'out'/'stage_roc_auc_summary.csv')
            self.assertEqual(summary['n'].tolist(),[3]*6)
            np.testing.assert_allclose(summary['roc_auc_mean'],[.5,.6,.7,.55,.65,.75],atol=1e-12)
            np.testing.assert_allclose(summary['roc_auc_sd'],[.1,.1,.1,.05,.05,.05],atol=1e-12)
            subjects=pd.read_csv(root/'out'/'subject_stage_roc_auc.csv')
            self.assertEqual(len(subjects),18)
            np.testing.assert_allclose(subjects.loc[subjects['subject']=='sub2','roc_auc'],[.5,.6,.7],atol=1e-12)
            with np.load(root/'out'/'comparison.npz',allow_pickle=False) as archive:
                np.testing.assert_allclose(archive['discrete_stage_roc_auc'],stage_values['discrete'])
                np.testing.assert_allclose(archive['nondiscrete_stage_roc_auc_sd'],[.05,.05,.05],atol=1e-12)
                for category in ('discrete','nondiscrete'):
                    self.assertEqual(archive[category+'_within_significant_mask'].shape,(3,5))
                    self.assertEqual(archive[category+'_within_tail'].item(),1)
            within=pd.read_csv(root/'out'/'within_clusters.csv')
            self.assertTrue({'category','cluster','p','n_cells','significant'}.issubset(within.columns))
            sensors=pd.read_csv(root/'out'/'sensor_stage_statistics.csv')
            self.assertIn('discrete_within_significant_cluster_member',sensors.columns)
            self.assertIn('nondiscrete_within_cluster_p',sensors.columns)

    def test_baseline_titles_and_equal_colorbars_leave_footer_space(self):
        import matplotlib.pyplot as plt
        names=np.array(['F3','F4','Cz','P3','P4'])
        info=mne.create_info(names.tolist(),100,'eeg').set_montage('standard_1020')
        maps=np.random.RandomState(5).normal(.02,.01,size=(3,3,5))
        fig=self.m.topomap_figure(maps,maps/2,names,info,np.zeros((3,5),bool),
            discrete_stage_roc_auc=np.array([[.4,.5,.6],[.5,.6,.7],[.6,.7,.8]]),
            nondiscrete_stage_roc_auc=np.array([[.5,.6,.7],[.55,.65,.75],[.6,.7,.8]]))
        try:
            fig.canvas.draw()
            self.assertIn('ROC AUC = 0.500 ± 0.100',fig.axes[0].get_title())
            self.assertIn('ROC AUC = 0.650 ± 0.050',fig.axes[4].get_title())
            self.assertNotIn('±',fig.axes[2].get_title())
            bars=fig.axes[9:]
            self.assertEqual(len(bars),3)
            self.assertEqual([ax.get_xlabel() for ax in bars],
                             ['ΔROC AUC', 'ΔROC AUC', 'ΔROC AUC difference'])
            self.assertIn('ROC AUC: mean ± sample SD',fig.texts[-1].get_text())
            self.assertNotIn('ROC_AUC',fig.texts[-1].get_text())
            sizes=np.array([[ax.get_position().width*fig.get_figwidth(),
                             ax.get_position().height*fig.get_figheight()] for ax in bars])
            np.testing.assert_allclose(sizes,[[sizes[0,0],sizes[0,1]]]*3,atol=1e-12)
            self.assertTrue(all(len(ax.get_xticks())==3 for ax in bars))
            renderer=fig.canvas.get_renderer()
            footer=fig.texts[-1].get_window_extent(renderer)
            for ax in bars:
                self.assertFalse(ax.get_tightbbox(renderer).overlaps(footer))
        finally:
            plt.close(fig)

    def test_render_failure_removes_baseline_exports(self):
        import json
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for category,ids in [('discrete',[1,2,3]),('nondiscrete',[11,12,13])]:
                for sid in ids:
                    self.write(root/category,self.payload('sub'+str(sid),category,.02))
            with patch.object(self.m,'topomap_figure',side_effect=RuntimeError('render failed')):
                with self.assertRaisesRegex(RuntimeError,'render failed'):
                    self.m.run_group(root/'discrete',root/'nondiscrete',root/'out',root/'fig',n_permutations=16)
            for filename in ('comparison.npz','stage_roc_auc_summary.csv','subject_stage_roc_auc.csv','within_clusters.csv'):
                self.assertFalse((root/'out'/filename).exists())
            self.assertEqual(json.loads((root/'out'/'status.json').read_text())['status'],'error')

    def test_joint_real_cluster_and_nine_head_plot(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for cat, ids, shift in [('discrete',range(1,5),.05),('nondiscrete',range(11,15),.001)]:
                for sid in ids:
                    self.write(root/cat,self.payload('sub'+str(sid),cat,shift))
            result=self.m.run_group(root/'discrete',root/'nondiscrete',root/'result',root/'figures',n_permutations=128)
            self.assertEqual(result['discrete_maps'].shape,(4,3,5))
            self.assertEqual(result['nondiscrete_maps'].shape,(4,3,5))
            self.assertTrue(np.all(result['difference'] > 0))
            self.assertEqual(result['significant_mask'].shape,(3,5))
            self.assertTrue(result['significant_mask'].any())
            self.assertTrue((root/'figures'/'confidence_pfi_stage_comparison.png').is_file())
            self.assertTrue((root/'figures'/'confidence_pfi_stage_comparison.pdf').is_file())
            table=pd.read_csv(root/'result'/'sensor_stage_statistics.csv')
            self.assertEqual(len(table),15)

    def test_zero_difference_has_no_significance(self):
        info=mne.create_info(['F3','F4','Cz','P3','P4'],100,'eeg').set_montage('standard_1020')
        adj, _=mne.channels.find_ch_adjacency(info,'eeg')
        a=np.zeros((4,3,5))
        result=self.m.compare_maps(a,a,adj,n_permutations=32)
        self.assertFalse(result['significant_mask'].any())

    def test_significant_sensor_rings_are_not_joined_by_lines(self):
        import matplotlib.pyplot as plt
        names=np.array(['F3','F4','Cz','P3','P4'])
        info=mne.create_info(names.tolist(),100,'eeg').set_montage('standard_1020')
        a=np.random.RandomState(1).normal(size=(4,3,5))*.01
        fig=self.m.topomap_figure(a,a/2,names,info,np.ones((3,5),bool))
        try:
            rings=[line for ax in fig.axes for line in ax.lines if line.get_marker()=='o']
            self.assertTrue(rings)
            self.assertTrue(all(line.get_linestyle() in ('None','none','') for line in rings))
        finally:
            plt.close(fig)

    def test_missing_error_cohort_and_shared_subject_are_not_silent(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for cat in ('discrete','nondiscrete'):
                self.write(root/cat,self.payload('sub1',cat,.01))
            with self.assertRaises(ValueError):
                self.m.run_group(root/'discrete',root/'nondiscrete',root/'result',root/'figures',n_permutations=16)
            self.assertFalse((root/'figures'/'confidence_pfi_stage_comparison.png').exists())

    def test_declared_missing_subject_and_manifest_identity_are_rejected(self):
        import json
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            manifest=root/'subjects.json'
            settings=dict(n_splits=2,n_repeats=1,n_jobs=1,test_size=.2,random_state=12345,c_value=1.,max_iter=3000)
            manifest.write_text(json.dumps(dict(schema='pfi-stage-jobs-v1',category='discrete',
                subjects=['sub1','sub2'],settings=settings)))
            parsed=self.m.read_manifest(manifest,'discrete')
            self.assertEqual(parsed['subjects'],['sub1','sub2'])
            with self.assertRaises(ValueError):
                self.m.read_manifest(manifest,'nondiscrete')
            for cat,ids in [('discrete',range(1,4)),('nondiscrete',range(11,14))]:
                for sid in ids:
                    self.write(root/cat,self.payload('sub'+str(sid),cat,.01))
            with self.assertRaises(ValueError):
                self.m.run_group(root/'discrete',root/'nondiscrete',root/'result',root/'figures',
                    subjects=dict(discrete=['sub1','sub2','sub3','sub4'],nondiscrete=['sub11','sub12','sub13']))
            table=pd.read_csv(root/'result'/'subjects.csv')
            self.assertTrue(((table['subject']=='sub4')&(table['status']=='error')).any())

    def test_manifest_failure_invalidates_old_report(self):
        import json
        with tempfile.TemporaryDirectory() as name:
            root=Path(name); out=root/'out'; fig=root/'fig'
            out.mkdir(); fig.mkdir()
            (out/'status.json').write_text(json.dumps(dict(schema=self.m.SCHEMA,status='done')))
            old=fig/'confidence_pfi_stage_comparison.png'; old.write_bytes(b'old image')
            for filename in ('stage_roc_auc_summary.csv','subject_stage_roc_auc.csv'):
                (out/filename).write_text('old baseline summary')
            with self.assertRaises(FileNotFoundError):
                self.m.main(['--discrete-root',str(root/'d'),'--nondiscrete-root',str(root/'n'),
                    '--result-dir',str(out),'--figure-dir',str(fig),
                    '--discrete-cohort',str(root/'missing.json')])
            self.assertFalse(old.exists())
            self.assertFalse((out/'stage_roc_auc_summary.csv').exists())
            self.assertFalse((out/'subject_stage_roc_auc.csv').exists())
            self.assertEqual(json.loads((out/'status.json').read_text())['status'],'error')

    def test_loaded_maps_and_fingerprint_are_one_snapshot(self):
        import hashlib
        with tempfile.TemporaryDirectory() as name:
            old=self.payload('sub1','discrete',.01)
            path=self.write(name,old)
            expected=hashlib.sha256(path.read_bytes()).hexdigest()
            new=self.payload('sub1','discrete',.2)
            original=self.m._read
            def changing_read(p):
                result=original(p)
                self.m.core().atomic_save(p,new)
                return result
            with patch.object(self.m,'_read',side_effect=changing_read):
                item=self.m.load_subject(path,'discrete','sub1')
            np.testing.assert_allclose(item['maps'],old['subject_importance'])
            self.assertEqual(item['sha256'],expected)

    def test_subject_update_is_blocked_during_group_publication(self):
        import threading
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for cat,ids,shift in [('discrete',range(1,5),.04),('nondiscrete',range(11,15),.001)]:
                for sid in ids:
                    self.write(root/cat,self.payload('sub'+str(sid),cat,shift))
            original=self.m.topomap_figure
            started=threading.Event()
            failures=[]
            def update():
                started.set()
                try:
                    self.m.core().run_subject('sub1',root/'discrete',root,overwrite=True,n_splits=1,n_repeats=1)
                except FileNotFoundError:
                    pass
                except BaseException as exc:
                    failures.append(exc)
            worker=threading.Thread(target=update)
            def during_render(*args,**kwargs):
                worker.start()
                self.assertTrue(started.wait(2))
                worker.join(.25)
                self.assertTrue(worker.is_alive(), 'Subject publication must wait for the group lock')
                path=self.m.core().subject_path(root/'discrete','sub1','discrete')
                self.assertEqual(self.m._read(path)['status'].item(),'done')
                return original(*args,**kwargs)
            with patch.object(self.m.core(),'load_subject_data',side_effect=FileNotFoundError('test missing EEG')):
                try:
                    with patch.object(self.m,'topomap_figure',side_effect=during_render):
                        result=self.m.run_group(root/'discrete',root/'nondiscrete',root/'out',root/'fig',n_permutations=16)
                finally:
                    if worker.ident is not None:
                        worker.join(10)
            self.assertFalse(worker.is_alive())
            self.assertEqual(failures,[])
            self.assertEqual(result['status'],'done')


if __name__=='__main__':
    unittest.main()
