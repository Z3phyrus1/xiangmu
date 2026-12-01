"""Generalization provenance and producer/reader regressions, using temporary inputs."""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mne
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import utils


def module(number):
    path = next(ROOT.glob(number + '.0*.py'))
    spec = importlib.util.spec_from_file_location('gen_safety_' + number, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def epochs(lock='r1', ids=(0, 2), keys=None):
    md = pd.DataFrame(dict(trial_id=ids, n_trials=3, recording='rec', lock=lock,
                           trial_key=keys or [f'sub18:sess1:rec:{i}' for i in ids],
                           s1b_schema='s1-common-mean-v2', s1b_applied=False,
                           s1b_start_s=-1.2, s1b_end_s=0., s1b_uV__Cz=0.))
    return mne.EpochsArray(np.ones((len(ids), 1, 81)), mne.create_info(['Cz'], 100, 'eeg'),
                          tmin=-.5, metadata=md, verbose=False)


class GeneralizationSafetyTests(unittest.TestCase):
    def test_pair_checks_trial_keys_behavior_order_and_channels(self):
        self.assertTrue(hasattr(utils, 'validate_generalization_pair'))
        behavior = pd.DataFrame({'block': [1, 1, 1], 'trial': [1, 2, 3], 'acc1': [0, 1, 1]})
        aligned = utils.validate_generalization_pair(epochs(), epochs('s2'), behavior, 'sess1')
        self.assertEqual(aligned.acc1.tolist(), [0, 1])
        for left, right, beh in (
            (epochs(), epochs('s2', keys=['wrong0', 'wrong2']), behavior),
            (epochs(), epochs('s2'), behavior.iloc[[1, 0, 2]]),
            (epochs(), epochs('s2').rename_channels({'Cz': 'Pz'}), behavior),
        ):
            with self.assertRaises(RuntimeError):
                utils.validate_generalization_pair(left, right, beh, 'sess1')

    def test_requested_crop_cannot_silently_shrink(self):
        self.assertTrue(hasattr(utils, 'crop_generalization_epochs'))
        with self.assertRaisesRegex(RuntimeError, 'window'):
            utils.crop_generalization_epochs(epochs(), (-.5, .8))
        ep = utils.crop_generalization_epochs(epochs(), (-.4, .2))
        np.testing.assert_allclose(ep.times[[0, -1]], [-.4, .2])

    def test_6_uses_sub2_fit_and_rejects_fractional_accuracy(self):
        mod = module('6')
        fits = pd.DataFrame({'id': [18, 18], 'model': ['other', 'sub2'], 'w1': [99., 1.5]})
        self.assertEqual(mod.get_subject_w1(fits, 18), 1.5)
        with self.assertRaisesRegex(RuntimeError, '0/1'):
            mod.prepare_labels(pd.DataFrame({'acc1': [0., .8, 1.], 'abs1': [1., 2., 3.]}), 1.5)

    def write_result(self, root, sub, session=None, **extra):
        directory = root / sub / session if session else root / sub
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (f'{sub}_{session}_generalization_results.npz' if session
                            else f'{sub}_generalization_results.npz')
        payload = dict(subject=sub, times_train=[-.1, 0.], times_test=[-.1, 0.],
                       scores_gen_acc=np.full((2, 2), .6), acc_status='done',
                       scores_gen_acc_status='done')
        if session:
            payload['session_set'] = session
        payload.update(extra)
        np.savez(path, **payload)
        return path

    def test_groups_reject_wrong_identity_failed_status_and_bad_times(self):
        for number in ('4', '7'):
            mod = module(number)
            with self.subTest(number=number), tempfile.TemporaryDirectory() as temp:
                root = Path(temp); session = 'early' if number == '7' else None
                self.write_result(root, 'sub18', session)
                self.write_result(root, 'sub55', session, subject='sub99')
                self.write_result(root, 'sub56', session, times_train=[0., -.1])
                self.write_result(root, 'sub57', session, acc_status='failed', scores_gen_acc_status='failed')
                with patch.object(mod, 'INPUT_ROOT', root), contextlib.redirect_stdout(io.StringIO()):
                    group = mod.load_group_data('scores_gen_acc', 'early' if session else mod.CONDITIONS['scores_gen_acc'])
                self.assertEqual(group['subjects'], ['sub18'])

    def test_7_never_falls_back_to_unrelated_npz(self):
        mod = module('7')
        with tempfile.TemporaryDirectory() as temp, patch.object(mod, 'INPUT_ROOT', Path(temp)):
            path = self.write_result(Path(temp), 'sub18', 'early')
            path.rename(path.with_name('unrelated.npz'))
            self.assertIsNone(mod.find_npz('sub18', 'early'))

    def test_new_and_legacy_metadata_cannot_mix(self):
        self.assertTrue(hasattr(utils, 'generalization_result_metadata'))
        meta = utils.generalization_result_metadata(epochs(), epochs('s2'), 'synthetic CV')
        for number in ('4', '7'):
            mod = module(number)
            with tempfile.TemporaryDirectory() as temp, patch.object(mod, 'INPUT_ROOT', Path(temp)):
                session = 'early' if number == '7' else None
                self.write_result(Path(temp), 'sub18', session, **meta)
                self.write_result(Path(temp), 'sub55', session)
                with contextlib.redirect_stdout(io.StringIO()):
                    group = mod.load_group_data('scores_gen_acc', session or mod.CONDITIONS['scores_gen_acc'])
                self.assertEqual(group['subjects'], ['sub18'])

    def test_3_reads_fif_pairs_and_preserves_targets_in_saved_result(self):
        mod = module('3')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); clean = root / 'clean' / 'sub18'; clean.mkdir(parents=True)
            epochs().save(clean / 'clean_epochs_response1_ICA_sub18_sess1-epo.fif', overwrite=True)
            epochs('s2').save(clean / 'clean_epochs_task2_ICA_sub18_sess1-epo.fif', overwrite=True)
            pd.DataFrame(dict(id=[18]*3, id_sess=['18cl01']*3, acc1=[0,0,1], acc2=[1,1,0],
                              abs1=[1.,2.,3.])).to_csv(root/'behavior.txt',sep=';',index=False)
            pd.DataFrame(dict(id=[18],model=['sub2'],w1=[2.])).to_csv(root/'fit.txt',sep=' ',index=False)
            with contextlib.ExitStack() as stack:
                for key, value in dict(CLEAN_EEG_ROOT=str(root/'clean'), BEHAVIOR_DIR=str(root),
                                       BEHAVIOR_FILENAME='behavior.txt', FIT_PAR_FILENAME='fit.txt',
                                       RESULTS_ROOT=str(root/'results'), FIGURES_ROOT=str(root/'figures')).items():
                    stack.enter_context(patch.object(mod.CS,key,value))
                data = mod.load_generalization_subject('sub18')
                self.assertEqual(data['y_acc1'].tolist(), [0,1])
                self.assertEqual(data['y_acc2'].tolist(), [1,0])
                self.assertEqual(data['beh_aligned']['_epoch_selection'].tolist(), [0,2])
                captured = []
                def decoder(**kwargs):
                    captured.append(kwargs)
                    return np.full((len(kwargs['times_train']),len(kwargs['times_test'])),.6),'done',''
                stack.enter_context(patch.object(mod,'run_generalization_condition',side_effect=decoder))
                mod.run_generalization(data)
                np.testing.assert_array_equal(captured[0]['y_train'],[0,1])
                np.testing.assert_array_equal(captured[0]['y_test'],[0,1])
                np.testing.assert_array_equal(captured[1]['y_test'],[0,1])
                np.testing.assert_array_equal(captured[2]['y_test'],[1])
                path=root/'results/cross_task_generalization/sub18/sub18_generalization_results.npz'
                with np.load(path,allow_pickle=False) as d:
                    metadata,warning=utils.validate_generalization_result(d,'sub18')
                    self.assertEqual(warning,'')
                    self.assertEqual(d['subject'].item(),'sub18')

    def test_empty_groups_save_audit_before_reporting_insufficient_subjects(self):
        for number in ('4','7'):
            mod=module(number)
            with tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack:
                root=Path(temp)
                for key,value in (('INPUT_ROOT',root),('RESULT_ROOT',root/'results'),('FIGURE_ROOT',root/'figures')):
                    stack.enter_context(patch.object(mod,key,value))
                condition='scores_gen_acc'
                with self.assertRaisesRegex(RuntimeError,'Too few subjects'):
                    if number=='4': mod.analyze_condition(condition,mod.CONDITIONS[condition])
                    else: mod.analyze_condition_session(condition,mod.CONDITIONS[condition],'early')
                folder=root/'results'/condition
                if number=='7': folder=folder/'early'
                self.assertEqual(len(pd.read_csv(folder/'included_subjects.csv')),0)
                self.assertTrue((folder/'metadata_warnings.csv').is_file())

    def test_3_generalization_respects_configured_parallel_jobs(self):
        mod=module('3')
        with tempfile.TemporaryDirectory() as temp, patch.object(mod,'n_jobs',2), patch.object(
                mod.utils,'run_generalization_core',return_value=np.full((2,2),.6)) as core:
            mod.run_generalization_condition(np.ones((4,1,2)),np.array([0,1,0,1]),
                np.ones((4,1,2)),np.array([0,1,0,1]),'sub18','test','test',temp,
                np.array([-.1,0.]),np.array([-.1,0.]))
            self.assertEqual(core.call_args.kwargs['n_jobs'],2)

    def test_6_real_early_pipeline_saves_group_readable_results(self):
        mod=module('6')
        with tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack:
            root=Path(temp); clean=root/'clean'/'sub18'; clean.mkdir(parents=True)
            frames=[]
            for session in (1,2):
                for lock,prefix in (('r1','response1'),('s2','task2')):
                    ep=epochs(lock,ids=tuple(range(12)))
                    md=ep.metadata.copy(); md['n_trials']=12
                    md['recording']=f'rec{session}'
                    md['trial_key']=[f'sub18:sess{session}:rec{session}:{i}' for i in range(12)]
                    ep.metadata=md
                    ep.save(clean/f'clean_epochs_{prefix}_ICA_sub18_sess{session}-epo.fif',overwrite=True)
                frames.append(pd.DataFrame(dict(id=[18]*12,id_sess=[f'18cl0{session}']*12,
                    acc1=[0,0,1,1]*3,abs1=[.5,2.]*6)))
            pd.concat(frames).to_csv(root/'behavior.txt',sep=';',index=False)
            pd.DataFrame(dict(id=[18,18],model=['other','sub2'],w1=[99.,1.])).to_csv(root/'fit.txt',sep=' ',index=False)
            for key,value in dict(EEG_ROOT=root/'clean',BEHAVIOR_FILE=root/'behavior.txt',FIT_FILE=root/'fit.txt',
                                  RESULT_ROOT=root/'results',FIGURE_ROOT=root/'figures',N_SPLITS=2,TEST_SIZE=.5).items():
                stack.enter_context(patch.object(mod,key,value))
            configs={lock:{**config,'crop':(-.01,.01)} for lock,config in mod.CS.LOCK_CONFIGS.items()}
            stack.enter_context(patch.object(mod.CS,'LOCK_CONFIGS',configs))
            mod.run_subject_session_set(SimpleNamespace(subject='sub18',session_set='early'))
            path=root/'results/sub18/early/sub18_early_generalization_results.npz'
            with np.load(path,allow_pickle=False) as d:
                self.assertEqual(d['w1'].item(),1.)
                self.assertEqual(d['scores_gen_acc_scores'].shape,(2,3,3))
                for key in ('scores_gen_acc','scores_gen_conf','scores_gen_conf_correct_trials'):
                    self.assertEqual(d[key+'_status'].item(),'done')
                self.assertEqual(utils.validate_generalization_result(d,'sub18','early')[1],'')
            group=module('7')
            with patch.object(group,'INPUT_ROOT',root/'results'):
                loaded=group.load_group_data('scores_gen_acc','early')
                self.assertEqual(loaded['subjects'],['sub18'])

    def test_empty_cluster_tables_keep_csv_headers(self):
        for number in ('4','7'):
            mod=module(number)
            table=mod.cluster_to_table([],[],np.array([-.1,0.]),np.array([-.1,0.]),(2,2))
            self.assertIn('cluster_p',table.columns)
            self.assertEqual(len(pd.read_csv(io.StringIO(table.to_csv(index=False)))),0)

    def test_pair_rejects_wrong_saved_subject_or_session(self):
        behavior=pd.DataFrame({'id':[18]*3,'acc1':[0,1,0]})
        for column,value in (('subject','sub99'),('session',2)):
            left,right=epochs(),epochs('s2')
            for ep in (left,right):
                md=ep.metadata.copy(); md[column]=value; ep.metadata=md
            with self.assertRaisesRegex(RuntimeError,column):
                utils.validate_generalization_pair(left,right,behavior,'sess1')


if __name__ == '__main__':
    unittest.main()
