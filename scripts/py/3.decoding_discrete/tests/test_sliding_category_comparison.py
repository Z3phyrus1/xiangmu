import importlib.util
from pathlib import Path
import tempfile
import unittest
import sys
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def load():
    spec=importlib.util.spec_from_file_location('sliding_comparison_tests',ROOT/'sliding_category_comparison.py')
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sample(offset=0., first=1):
    rng=np.random.RandomState(first)
    return dict(subjects=['sub'+str(i) for i in range(first,first+5)],
        times=np.arange(8)/100.,series={'auc':rng.normal(.55+offset,.008,(5,8))},
        config={'baseline':[-.1,0.],'cv':'fixed'},sources=[],audit=[])


def write_fixture(m,root,profile,category,subject,offset=0.):
    source=m.source_module(profile,category,root)
    base=Path(root)/'results'/(m.PROFILES[profile]['input']+'_'+category)/subject
    base.mkdir(parents=True,exist_ok=True)
    times=np.arange(8)/100.
    curve=.54+offset+int(subject[3:])*.0001+np.arange(8)*.001
    common=dict(sub=subject,subject=subject,load_data='s1',decode_type='acc1',decode_method='sliding',
        label_definition='acc1',scores_mean=curve,times=times,baseline=[-.1,0.],crop=[-.5,.3],
        resample_hz=100.,cv_description='fixed logistic CV',
        preprocessing_schema=source.utils.CS.PREPROCESSING_SCHEMA if profile!='dotline' else 's1-common-mean-v2',
        crop_r1=[-.5,.5],crop_s2=[-.5,.3],crop_s1=[-.5,.3],
        n_splits=2,test_size=.2,random_state=12345,fit_par_model='test',logreg_c=1.,metric='roc_auc',chance_level=.5)
    if profile in ('all','gate','session'):
        if profile=='gate':
            common.update(gate_rule=source.GATE_RULE,n_trials_before_gate=100,n_trials_after_gate=80)
        for part in (('early','late') if profile=='session' else ('',)):
            tail=('_'+part if part else '')+('_gateabs2_scores' if profile=='gate' else '_scores')
            np.savez_compressed(base/f'{subject}_s1_acc1_sliding{tail}_{category}.npz',
                **{**common,'session_set':part,'scores_mean':curve+(.02 if part=='late' else 0)})
    elif profile=='confidence':
        common.update(analysis='confidence',confidence_rule='abs1 >= w1',auc_label='accuracy',auc_labels=['acc1','acc2'],
                      confidence_conditioned_schema=source.CONFIDENCE_CONDITIONED_SCHEMA)
        for prefix,kind,extra in [('task1_stim_acc1_low_conf_auc','low',0.),('task1_stim_acc1_high_conf_auc','high',.02)]:
            common.update({prefix+'_status':'done',prefix+'_load_data':'s1',prefix+'_decode_type':'acc1',
                prefix+'_confidence_group':kind,prefix+'_scores_mean':curve+extra,prefix+'_times':times})
        np.savez_compressed(base/f'{subject}_confidence_conditioned_auc_{category}.npz',**common)
    elif profile in ('distance','difficulty'):
        key='t1_resp_abs_minus_w1' if profile=='distance' else 't1_resp_conf_all'
        common.update(times_t1_resp=times,times_t2_stim=times)
        common.update({key+'_status':'done',key+'_scores_mean':curve})
        if profile=='distance':
            common.update(metric='r2',chance_level=0.,ridge_alpha=1.,target_rule_t1_abs='abs1-w1',target_rule_t1_s='s1-w1',
                          target_rule_t2_abs='abs2-w1',target_rule_t2_s='s2-w1')
            suffix='Task1Resp_Task2Stim_ConfidenceDistance_sliding_scores'
        else:
            common.update(model_json='{"C":1}',difficulty_rule='abs1 threshold',difficulty_threshold=1.)
            suffix='confidence_by_difficulty_scores'
        np.savez_compressed(base/f'{subject}_{suffix}_{category}.npz',**common)
    elif profile=='dotline_within':
        spec=importlib.util.spec_from_file_location('within_comparison_fixture',ROOT/'tests'/'test_dot_line_within_group.py')
        fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
        values=fixture.fixture(subject)
        values['category']=category
        values['scores_test_raw']=values['scores_test_raw']+offset
        values['scores_test_mean']=values['scores_test_raw'].mean(axis=0)
        np.savez_compressed(base/f'{subject}_s1_w1_dot_sliding_scores_{category}.npz',**values)
    else:
        spec=importlib.util.spec_from_file_location('dotline_comparison_fixture',ROOT/'tests'/'test_dot_line_group.py')
        fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
        values=fixture.payload(subject,level=.55+offset)
        values['category']=category
        np.savez_compressed(base/f'{subject}_s1_acc1_dot_to_line_sliding_scores_{category}.npz',**values)


class CategoryComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=load()

    def test_overlay_event_labels_tight_limits_and_best_legend(self):
        a=sample(first=1)
        mask=dict(mask=np.zeros(len(a['times']),bool))
        statistics={'auc':mask}
        panels={'auc':dict(reference=.5,metric='ROC-AUC',within='cluster_greater')}
        for lock,label in [('s1','Time to stimulus (s)'),('r1','Time to response (s)')]:
            with self.subTest(lock=lock):
                fig=self.m.plot_group('Target s1 mentioned in title',a,statistics,panels,lock=lock)
                try:
                    ax=fig.axes[0]
                    self.assertEqual(ax.get_xlabel(),label)
                    self.assertEqual(ax.get_ylabel(),'ROC AUC')
                    np.testing.assert_array_equal(ax.get_xlim(),[a['times'][0],a['times'][-1]])
                    self.assertEqual(ax.get_legend()._loc,0)
                    self.assertFalse(ax.spines['top'].get_visible())
                    self.assertFalse(ax.spines['right'].get_visible())
                    self.assertFalse(any(g.get_visible() for g in ax.get_xgridlines()+ax.get_ygridlines()))
                    fig.canvas.draw()
                    label_box=ax.yaxis.label.get_window_extent(fig.canvas.get_renderer())
                    self.assertGreaterEqual(label_box.x0,fig.bbox.x0+2)
                finally:
                    plt.close(fig)

    def test_all_group_entry_numbers(self):
        self.assertEqual({v['number'] for v in self.m.PROFILES.values()},{4,8,12,16,20,24,39,43})
        for profile,settings in self.m.PROFILES.items():
            path=ROOT/settings['entry']
            self.assertTrue(path.is_file(),profile)
            self.assertTrue(path.name.startswith(str(settings['number'])+'.1.'))

    def test_three_panel_overlay_legends_fit_beside_axes_and_significance_bars(self):
        a=sample()
        keys=('early','late','late_minus_early')
        raw=a['series']['auc']
        a['series']=dict(early=raw,late=raw+.02,late_minus_early=raw*.1)
        panels={key:dict(reference=0. if key=='late_minus_early' else .5,
                        metric='ΔROC-AUC' if key=='late_minus_early' else 'ROC-AUC',
                        within='cluster_two_sided' if key=='late_minus_early' else 'cluster_greater')
                for key in keys}
        mask=dict(mask=np.ones(len(a['times']),bool))
        statistics={key:mask for key in keys}
        fig=self.m.plot_group('R1 | session comparison',a,statistics,panels,lock='r1')
        try:
            fig.canvas.draw()
            renderer=fig.canvas.get_renderer()
            boxes=[ax.get_legend().get_window_extent(renderer) for ax in fig.axes]
            for box in boxes:
                self.assertGreaterEqual(box.x0,fig.bbox.x0)
                self.assertLessEqual(box.x1,fig.bbox.x1)
                self.assertGreaterEqual(box.y0,fig.bbox.y0)
                self.assertLessEqual(box.y1,fig.bbox.y1)
                for ax in fig.axes:
                    self.assertFalse(box.overlaps(ax.bbox))
                    for line in ax.lines:
                        if 'significant' in line.get_label():
                            self.assertFalse(line.get_transform().transform_path(line.get_path()).intersects_bbox(box))
            for i,box in enumerate(boxes):
                for other in boxes[i+1:]:
                    self.assertFalse(box.overlaps(other))
        finally:
            plt.close(fig)

    def test_all_original_and_within_readers_and_category_isolation(self):
        import sys
        old=sys.modules.get('utils')
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for profile in self.m.PROFILES:
                condition=next(c for c in self.m.condition_catalog(profile) if c['lock'] in ('s1','r1'))
                # Specialized fixtures use their first R1 condition.
                if profile in ('distance','difficulty'):
                    condition=self.m.condition_catalog(profile)[0]
                with self.subTest(profile=profile):
                    for sid in range(1,4):
                        write_fixture(self.m,root,profile,'discrete','sub'+str(sid))
                    g=self.m.load_category(profile,'discrete',condition,root)
                    self.assertEqual(len(g['subjects']),3)
                    self.assertEqual(len(g['sources']),6 if profile=='session' else 3)
                    self.assertTrue(all(s['category']=='discrete' for s in g['sources']))
                    self.m.validate_group(g)
            with self.assertRaisesRegex(ValueError,'discrete category'):
                self.m.source_module('all','nondiscrete',root)
            self.assertIs(sys.modules.get('utils'),old)

    def test_end_to_end_real_standard_archives_and_npz_without_pickle(self):
        import json
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for sid in range(1,6):
                write_fixture(self.m,root,'all','discrete','sub'+str(sid),.05)
            self.assertFalse((root/'results'/'decoding_idsess_nondiscrete').exists())
            result=self.m.analyze_condition('all',dict(key='s1_acc1_sliding',lock='s1',target='acc1'),
                project_root=root,n_permutations=128)
            out=root/'results'/self.m.GROUP_NAME/'all'/'s1_acc1_sliding'
            self.assertEqual(json.loads((out/'status.json').read_text())['status'],'done')
            self.assertEqual(result['auc_discrete_data'].shape,(5,8))
            with np.load(out/'comparison.npz',allow_pickle=False) as saved:
                for key in saved.files:
                    saved[key]
                self.assertEqual(str(saved['category']),'discrete')
                self.assertFalse(any('nondiscrete' in key or 'between' in key for key in saved.files))
                group=self.m.load_category('all','discrete',
                    dict(key='s1_acc1_sliding',lock='s1',target='acc1'),root)
                original=self.m.within_test(group['series']['auc'],n_permutations=128)
                np.testing.assert_array_equal(saved['auc_discrete_t_obs'],original['t_obs'])
                np.testing.assert_array_equal(saved['auc_discrete_mask'],original['mask'])
            figures = list((root/'figures'/self.m.GROUP_NAME).glob('all__s1_acc1_sliding__category_comparison__*.pdf'))
            self.assertEqual(len(figures), 1)
            self.assertFalse((root/'figures'/self.m.GROUP_NAME/'all').exists())

    def test_personal_w1_thresholds_keep_shared_label_rule(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for sid in range(1,4):
                subject='sub'+str(sid)
                write_fixture(self.m,root,'all','discrete',subject)
                folder=root/'results'/'decoding_idsess_discrete'/subject
                old=folder/f'{subject}_s1_acc1_sliding_scores_discrete.npz'
                with np.load(old,allow_pickle=False) as f:
                    d={k:f[k] for k in f.files}
                d.update(decode_type='w1',label_definition=f'abs1 >= sub2.w1 (w1={sid/10.})')
                np.savez_compressed(folder/f'{subject}_s1_w1_sliding_scores_discrete.npz',**d)
            g=self.m.load_category('all','discrete',dict(key='s1_w1_sliding',lock='s1',target='w1'),root)
            self.assertEqual(g['config']['label_definition'],'abs1 < sub2.w1 | abs1 >= sub2.w1')
            self.assertEqual(len(set(r['label_definition'] for r in g['sources'])),3)

    def test_group_validation_rejects_duplicate_subjects_and_irregular_times(self):
        group=sample()
        self.m.validate_group(group)
        for key,value in [('subjects',['sub1']*5),
                          ('times',np.array([0.,.01,.02,.03,.04,.05,.06,.08])),
                          ('series',{'auc':np.full((5,8),np.nan)})]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                self.m.validate_group({**group,key:value})

    def test_session_and_confidence_panels_keep_within_subject_differences(self):
        early=np.arange(40).reshape(5,8)/1000.+.5
        for profile,keys in [('session',('early','late','late_minus_early')),
                             ('confidence',('low','high','high_minus_low'))]:
            g=self.m.normalize_group(profile,dict(subjects=['sub'+str(i) for i in range(5)],
                times=np.arange(8)/100.,early=early,late=early+.02,
                low_data=early,high_data=early+.02))
            self.assertEqual(set(g['series']),set(keys))
            np.testing.assert_allclose(g['series'][keys[2]],.02)

    def test_confidence_difference_uses_original_bh_fdr(self):
        a=sample()['series']['auc']-.5
        source=self.m.source_module('confidence','discrete')
        expected=source.run_paired_ttest(a)
        observed=self.m.within_test(a,method='paired_fdr',reference=0.,n_permutations=32)
        np.testing.assert_allclose(observed['p_values'],expected['p_vals'])
        np.testing.assert_allclose(observed['p_fdr'],expected['p_fdr'])
        np.testing.assert_array_equal(observed['mask'],expected['reject_fdr'])

    def test_confidence_fdr_preserves_original_finite_timepoint_family(self):
        x=np.zeros((10,100))
        x[:,0]=np.random.RandomState(15).normal(.05,.05,10)
        expected=self.m.source_module('confidence','discrete').run_paired_ttest(x)
        observed=self.m.within_test(x,method='paired_fdr',reference=0.)
        self.assertTrue(expected['reject_fdr'][0])
        np.testing.assert_array_equal(observed['mask'],expected['reject_fdr'])
        self.assertAlmostEqual(observed['p_fdr'][0],expected['p_fdr'][0])
        self.assertFalse(observed['mask'][1:].any())

    def test_confidence_footer_distinguishes_fdr_timepoints_from_clusters(self):
        a=sample()
        a['series']={'high_minus_low':a['series']['auc']-.5}
        stats=dict(mask=np.zeros(8,bool))
        fig=self.m.plot_group('confidence',a,
            {'high_minus_low':stats},
            {'high_minus_low':dict(reference=0.,metric='ΔROC-AUC',within='paired_fdr')},lock='s1')
        try:
            self.assertTrue(any('BH-FDR timepoints' in text.get_text() for text in fig.texts))
        finally:
            plt.close(fig)

    def test_figure_has_only_discrete_curve_and_its_significance(self):
        a=sample()
        stats=dict(mask=np.array([False,True,False,False,False,False,False,False]))
        fig=self.m.plot_group('example',a,{'auc':stats},
            {'auc':dict(reference=.5,metric='ROC-AUC',within='cluster_greater')},lock='s1')
        try:
            ax=fig.axes[0]
            lines={line.get_label():line for line in ax.lines}
            self.assertEqual(lines['discrete'].get_linestyle(),'-')
            self.assertEqual([text.get_text() for text in ax.get_legend().get_texts()],
                ['discrete','discrete significant'])
            bars={line.get_label():line for line in ax.lines if 'significant' in line.get_label()}
            self.assertEqual(set(bars),{'discrete significant'})
            self.assertEqual(bars['discrete significant'].get_color(),'yellow')
            self.assertGreater(np.ptp(bars['discrete significant'].get_xdata()),0.)
            np.testing.assert_allclose(ax.get_ylim(),[.45,.65])
        finally:
            plt.close(fig)

    def test_failure_removes_previous_report(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name); out=root/'out'; fig=root/'fig'; out.mkdir();fig.mkdir()
            old_subjects=out/'s1_acc1_sliding'/'subjects.csv'
            old_subjects.parent.mkdir()
            old_subjects.write_text('old participant list')
            target=fig/'s1_acc1_sliding';target.mkdir()
            old=target/'category_comparison.png';old.write_bytes(b'old')
            with patch.object(self.m,'load_category',side_effect=ValueError('bad source')):
                with self.assertRaises(ValueError):
                    self.m.analyze_condition('all',dict(key='s1_acc1_sliding',lock='s1',target='acc1'),
                        result_root=out,figure_root=fig,n_permutations=16)
            self.assertFalse(old.exists())
            self.assertFalse(old_subjects.exists())

    def test_empty_dotline_reports_original_reason_and_saves_subject_audit(self):
        import csv
        condition=dict(key='s1_acc1_dot_to_line_sliding',lock='s1',target='acc1',direction='dot_to_line')
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for subject in ('sub1','sub2','sub3'):
                (root/'results'/'decoding_dot_line_cross_discrete'/subject).mkdir(parents=True)
            with self.assertRaisesRegex(ValueError,'discrete.*included=0.*skipped=3.*missing selected-condition scores'):
                self.m.analyze_condition('dotline',condition,project_root=root,n_permutations=4)
            path=root/'results'/self.m.GROUP_NAME/'dotline'/condition['key']/'subjects.csv'
            with path.open(encoding='utf-8') as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),3)
            self.assertEqual({r['category'] for r in rows},{'discrete'})
            self.assertEqual({r['status'] for r in rows},{'skipped'})
            self.assertTrue(all('missing selected-condition scores' in r['reason'] for r in rows))

    def test_second_category_directory_is_never_read(self):
        import csv
        condition=dict(key='s1_acc1_dot_to_line_sliding',lock='s1',target='acc1',direction='dot_to_line')
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for sid in range(1,4):
                write_fixture(self.m,root,'dotline','discrete','sub'+str(sid))
            for subject in ('sub11','sub12'):
                (root/'results'/'decoding_dot_line_cross_nondiscrete'/subject).mkdir(parents=True)
            result=self.m.analyze_condition('dotline',condition,project_root=root,n_permutations=4)
            self.assertEqual(result['auc_discrete_data'].shape[0],3)
            path=root/'results'/self.m.GROUP_NAME/'dotline'/condition['key']/'subjects.csv'
            with path.open(encoding='utf-8') as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),3)
            self.assertEqual(sum(r['status']=='included' for r in rows),3)
            self.assertEqual({r['category'] for r in rows},{'discrete'})

    def test_rejected_accuracy_files_are_reported_without_relaxing_validation(self):
        import csv
        condition=dict(key='s1_acc1_dot_to_line_sliding',lock='s1',target='acc1',direction='dot_to_line')
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for sid in range(1,4):
                subject='sub'+str(sid)
                write_fixture(self.m,root,'dotline','discrete',subject)
                path=root/'results'/'decoding_dot_line_cross_discrete'/subject/f'{subject}_s1_acc1_dot_to_line_sliding_scores_discrete.npz'
                with np.load(path,allow_pickle=False) as archive:
                    values={key:archive[key] for key in archive.files}
                values['w1']=.8
                np.savez_compressed(path,**values)
            with self.assertRaisesRegex(ValueError,'rejected=3.*w1 must be NaN'):
                self.m.analyze_condition('dotline',condition,project_root=root,n_permutations=4)
            path=root/'results'/self.m.GROUP_NAME/'dotline'/condition['key']/'subjects.csv'
            with path.open(encoding='utf-8') as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),3)
            self.assertEqual({row['status'] for row in rows},{'rejected'})


if __name__=='__main__':
    unittest.main()
