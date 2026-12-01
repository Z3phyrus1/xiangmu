"""Real small-data pattern fits and pattern-only export; never use real EEG."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import mne
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_script(path):
    spec = importlib.util.spec_from_file_location('haufe_test_' + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HaufePatternTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_script(ROOT / '3.0.server_single_subject_decoding_all.py')

    def data(self, subject='sub79', channels=3):
        rng = np.random.RandomState(14)
        y = np.tile([0, 1], 12)
        names = ['Cz', 'Pz', 'Fz'][:channels]
        X = rng.normal(size=(24, channels, 4)) * 1e-6
        X[:, 0, :] += y[:, None] * 2e-6
        epochs = mne.EpochsArray(X, mne.create_info(names, 100, 'eeg'),
                                 tmin=0, verbose=False)
        epochs.set_montage('standard_1020')
        return dict(subject=subject, epochs=epochs, w1=1.,
                    beh_aligned=pd.DataFrame({'acc1': y, 'acc2': 1-y,
                                              'abs1': np.where(y, .5, 1.5)}),
                    behavior_sessions=['79_1'], keep_sessions=['sess1'])

    def fit(self, data):
        epochs = data['epochs']
        result, status, message = self.module.run_pattern_condition(
            epochs.get_data(copy=True), data['beh_aligned']['acc1'].to_numpy(),
            epochs.times, epochs.ch_names, 'synthetic', 12345)
        self.assertEqual(status, 'done', message)
        self.assertIsNotNone(result, message)
        return result

    def test_real_fit_preserves_classes_and_numeric_pattern(self):
        data = self.data()
        result = self.fit(data)
        self.assertEqual(result['patterns'].shape, (3, 4))
        np.testing.assert_array_equal(result['classes'], [0, 1])
        # Independent covariance calculation for the first fitted time point.
        X = data['epochs'].get_data(copy=True)[:, :, 0]
        scaler = StandardScaler().fit(X)
        Z = scaler.transform(X)
        model = LogisticRegression(solver='liblinear', penalty='l1', class_weight='balanced',
                                   C=self.module.CS.DEFAULT_LOGREG_C, max_iter=self.module.CS.DEFAULT_MAX_ITER,
                                   random_state=12345).fit(Z, data['beh_aligned']['acc1'])
        expected = np.cov(Z.T).dot(model.coef_.ravel())
        expected = expected * scaler.scale_
        np.testing.assert_allclose(result['patterns'][:, 0], expected, rtol=1e-10)

    def test_single_channel_retains_channel_axis(self):
        result = self.fit(self.data(channels=1))
        self.assertEqual(result['patterns'].shape, (1, 4))
        self.assertTrue(np.isfinite(result['patterns']).all())

    def test_default_sliding_still_saves_auc_and_patterns(self):
        module = self.module
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            with patch.object(module.CS, 'RESULTS_ROOT', str(tmp / 'results')), \
                    patch.object(module.CS, 'FIGURES_ROOT', str(tmp / 'figures')), \
                    patch.object(module.CS, 'DEFAULT_N_SPLITS', 2), \
                    patch.object(module.utils, 'load_selected_subject', return_value=self.data()), \
                    patch.object(sys, 'argv', ['decode.py', '--subject', 'sub79',
                                              '--load-data', 'r1', '--decode-type', 'acc1',
                                              '--n-jobs', '1']):
                result = module.main()
            out = tmp / 'results/decoding_idsess/sub79'
            with np.load(out / 'sub79_r1_acc1_sliding_scores.npz') as saved:
                self.assertEqual(saved['scores_raw'].shape, (2, 4))
                np.testing.assert_array_equal(saved['scores_raw'], result['scores'])
            with np.load(out / 'sub79_r1_acc1_sliding_patterns.npz') as saved:
                self.assertEqual(saved['patterns'].shape, (3, 4))
            self.assertTrue((tmp / 'figures/decoding_idsess/sub79/sub79_r1_acc1_sliding_basic.png').is_file())

    def seed_score(self, module, data, tmp, extra=()):
        def chosen(flag, default):
            return extra[list(extra).index(flag)+1] if flag in extra else default
        subject=chosen('--subject',module.sub)
        lock=chosen('--load-data',module.load_data)
        target=chosen('--decode-type',module.decode_type)
        out=tmp/'results/decoding_idsess'/subject
        out.mkdir(parents=True,exist_ok=True)
        core=subject+'_'+lock+'_'+target+'_sliding'
        score=out/(core+'_scores.npz')
        if score.exists():return
        request=module.utils.resolve_decoding_request(subject,lock,target,'sliding')
        y,label=module.utils.select_sliding_label(data['beh_aligned'],request,data['w1'])
        request['label_definition']=label
        meta=dict(n_trials=len(y),n_jobs=1,behavior_sessions=np.asarray(data['behavior_sessions']),
                  eeg_sessions=np.asarray(data['keep_sessions']),
                  cv_description='StratifiedShuffleSplit(n_splits={}, test_size={}, random_state={})'.format(
                      module.CS.DEFAULT_N_SPLITS,module.CS.DEFAULT_TEST_SIZE,module.CS.DEFAULT_RANDOM_STATE))
        np.savez_compressed(score,**request,**meta,times=data['epochs'].times,
                            scores_raw=np.full((module.CS.DEFAULT_N_SPLITS,len(data['epochs'].times)),.6))
        table=data['beh_aligned'].copy();table['decoding_label']=y
        table.to_csv(out/(core+'_behavior.csv'),index=False)

    def invoke(self, module, data, tmp, extra=()):
        self.seed_score(module,data,tmp,extra)
        with patch.object(module.CS, 'RESULTS_ROOT', str(tmp / 'results')), \
                patch.object(module.CS, 'FIGURES_ROOT', str(tmp / 'figures')), \
                patch.object(module.utils, 'load_selected_subject', return_value=data), \
                patch.object(module.utils, 'run_sliding_decoding_core',
                             side_effect=AssertionError('pattern-only must not refit AUC')), \
                patch.object(sys, 'argv', ['decode.py', '--analysis',
                                          'selected_patterns_only', *extra]):
            try:
                return module.main()
            except SystemExit as exc:
                self.fail('selected pattern-only CLI rejected: ' + str(exc))

    def test_selected_export_does_not_touch_scores_behavior_or_figures(self):
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            out = tmp / 'results/decoding_idsess/sub79'
            out.mkdir(parents=True)
            prefix = 'sub79_s1_acc1_sliding'
            existing = [out / (prefix + suffix) for suffix in
                        ('_scores.npz', '_behavior.csv', '_alignment.txt')]
            # Valid existing score/behavior provenance must remain byte-identical.
            self.seed_score(self.module,self.data(),tmp,['--subject','sub79','--load-data','s1','--decode-type','acc1'])
            existing[-1].write_bytes(b'existing alignment report must remain unchanged')
            before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in existing}
            self.invoke(self.module, self.data(), tmp,
                        ['--subject', 'sub79', '--load-data', 's1', '--decode-type', 'acc1'])
            for path, state in before.items():
                self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), state)
            self.assertFalse((tmp / 'figures').exists())
            with np.load(out / (prefix + '_patterns.npz'), allow_pickle=False) as saved:
                self.assertEqual(saved['patterns'].shape, (3, 4))
                self.assertEqual(saved['load_data'].item(), 's1')
                self.assertEqual(saved['label_definition'].item(), 'acc1')
                self.assertEqual(saved['ch_pos'].shape, (3, 3))
                np.testing.assert_array_equal(saved['classes'], [0, 1])
            group_script = load_script(ROOT / '12.0.group_pattern_topomaps.py')
            bundle = group_script.load_subject_pattern(out / (prefix + '_patterns.npz'), '')
            self.assertEqual(bundle['subject'], 'sub79')
            self.assertEqual(bundle['patterns'].shape, (3, 4))
            self.assertEqual(bundle['standard_meta']['decode_type'], 'acc1')

    def test_pattern_only_failure_is_not_reported_as_success(self):
        data = self.data()
        data['beh_aligned']['acc1'] = 1
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            with self.assertRaisesRegex(RuntimeError, 'patterns'):
                self.invoke(self.module, data, tmp,
                            ['--subject', 'sub79', '--decode-type', 'acc1'])
            self.assertFalse(list(tmp.rglob('*patterns.npz')))

    def test_known_subject_single_class_w1_is_skipped_without_output(self):
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            for subject in ('sub44', 'sub67'):
                data = self.data(subject=subject)
                data['beh_aligned']['abs1'] = .5
                for lock in ('s1', 'r1', 's2'):
                    with self.subTest(subject=subject, lock=lock):
                        result = self.invoke(self.module, data, tmp,
                                             ['--subject', subject, '--load-data', lock,
                                              '--decode-type', 'w1'])
                        self.assertIsNone(result)
            self.assertFalse(list(tmp.rglob('*patterns.npz')))

    def test_known_subject_two_class_w1_is_still_fitted(self):
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            for subject in ('sub44', 'sub67'):
                with self.subTest(subject=subject):
                    self.invoke(self.module, self.data(subject=subject), tmp,
                                ['--subject', subject, '--load-data', 'r1',
                                 '--decode-type', 'w1'])
                    self.assertTrue((tmp / f'results/decoding_idsess/{subject}/'
                                     f'{subject}_r1_w1_sliding_patterns.npz').is_file())

    def test_single_class_exception_is_limited_to_known_subjects_w1(self):
        for subject, target in [('sub79', 'w1'), ('sub44', 'acc1'),
                                ('sub44', 'acc2'), ('sub67', 'acc1'), ('sub67', 'acc2')]:
            with self.subTest(subject=subject, target=target), \
                    tempfile.TemporaryDirectory() as name:
                data = self.data(subject=subject)
                data['beh_aligned']['abs1'] = .5
                data['beh_aligned']['acc1'] = 1
                data['beh_aligned']['acc2'] = 1
                with self.assertRaisesRegex(RuntimeError, 'patterns'):
                    self.invoke(self.module, data, Path(name),
                                ['--subject', subject, '--decode-type', target])

    def test_generated_nine_combinations_use_their_own_defaults(self):
        generator_path = ROOT / '3.1.generate_jobs_decoding_all.py'
        if not generator_path.is_file():
            self.skipTest('Legacy generator archived; active category snapshot jobs are tested separately')
        generator = load_script(generator_path)
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            output = generator.generate_subject_bundle(['sub79'], tmp / 'jobs')
            scripts = sorted(output.glob('decode_*.py'))
            self.assertEqual(len(scripts), 9)
            for path in scripts:
                module = load_script(path)
                self.invoke(module, self.data(), tmp)
            out = tmp / 'results/decoding_idsess/sub79'
            actual = {p.name for p in out.iterdir()}
            expected = {f'sub79_{lock}_{target}_sliding_patterns.npz'
                        for lock in ('s1', 'r1', 's2') for target in ('acc1', 'acc2', 'w1')}
            self.assertEqual(actual, expected)
            for path in out.iterdir():
                with np.load(path, allow_pickle=False) as saved:
                    self.assertEqual(saved['patterns'].shape, (3, 4))
                    self.assertEqual(saved['sub'].item(), 'sub79')
                    self.assertTrue(np.isfinite(saved['patterns']).all())


if __name__ == '__main__':
    unittest.main()
