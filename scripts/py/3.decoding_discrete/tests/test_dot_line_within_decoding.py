"""Synthetic within-domain EEG fits and trial provenance, no real EEG access."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import mne
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CATEGORY = ROOT.name.removeprefix('3.decoding_')
sys.path.insert(0, str(ROOT))


def load_single(path=None, name='dot_line_within_single_test'):
    path = path or ROOT / '42.0.single_subject_dot_line_within_decoding.py'
    spec = importlib.util.spec_from_file_location(name + '_' + CATEGORY, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic(subject='sub18', lock='s1'):
    sessions = np.repeat([1, 2], 20)
    trials = np.tile(np.arange(20), 2)
    y = np.tile([0, 1], 20)
    sid = int(subject[3:])
    is_dot = (sid + sessions) % 2 == 1
    s1 = np.where(is_dot, 11, 21) + y
    s2 = np.where(is_dot, 21, 11) + y
    keys = [f'{subject}:sess{s}:record{s}:{i}' for s, i in zip(sessions, trials)]
    metadata = pd.DataFrame(dict(subject=subject, session=sessions, lock=lock,
        trial_id=trials, trial_key=keys, s1_code=s1, s2_code=s2))
    X = np.random.RandomState(25).normal(size=(40, 2, 3))
    X[:, 0] += y[:, None] * 1.5
    X[20:] += 8
    events = np.column_stack([np.arange(40) * 5, np.zeros(40, dtype=int),
                              s2 if lock == 's2' else s1])
    epochs = mne.EpochsArray(X, mne.create_info(['Cz', 'Pz'], 100, 'eeg'),
        events=events, metadata=metadata, tmin=0, verbose=False)
    behavior = pd.DataFrame(dict(id=sid, id_sess=[f'{sid}_{s}' for s in sessions],
        _eeg_session=[f'sess{s}' for s in sessions], _epoch_trial_id=trials,
        _epoch_trial_key=keys, acc1=1-y, acc2=1-y,
        abs1=np.where(y, 1., .5), abs2=np.where(y, .5, 1.)))
    return dict(subject=subject, epochs=epochs, beh_aligned=behavior, w1=1.,
                behavior_sessions=[f'{sid}_1', f'{sid}_2'], keep_sessions=['sess1', 'sess2'])


class WithinDomainSingleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_single()

    def test_manual_train_only_scaler_auc_and_local_splits(self):
        """Using all-domain data or a prefit scaler changes these real fits."""
        data = synthetic()
        X = data['epochs'].get_data(copy=True)
        y = (data['beh_aligned']['abs1'].to_numpy() >= 1.).astype(int)
        domains = self.m.classify_domains(data['epochs'], data['beh_aligned'], 'sub18', 's1')
        for domain in ('dot', 'line'):
            result = self.m.run_within_decoding(X, y, domains, data['epochs'].times,
                domain, n_splits=3, test_size=.2, random_state=7, n_jobs=1)
            selected = np.flatnonzero(domains == domain)
            np.testing.assert_array_equal(result['selected_indices'], selected)
            np.testing.assert_array_equal(result['y'], y[selected])
            self.assertEqual(result['original_n_trials'], 40)
            self.assertEqual(result['train_indices'].shape, (3, 16))
            self.assertEqual(result['test_indices'].shape, (3, 4))
            expected_splits = list(StratifiedShuffleSplit(n_splits=3, test_size=.2,
                random_state=7).split(X[selected], y[selected]))
            for repeat, (train, test) in enumerate(expected_splits):
                np.testing.assert_array_equal(result['train_indices'][repeat], train)
                np.testing.assert_array_equal(result['test_indices'][repeat], test)
                self.assertFalse(set(train) & set(test))
                self.assertEqual(set(train) | set(test), set(range(20)))
                self.assertEqual(set(y[selected][train]), {0, 1})
                self.assertEqual(set(y[selected][test]), {0, 1})
                for time in range(3):
                    scaler = StandardScaler().fit(X[selected][train, :, time])
                    classifier = LogisticRegression(C=1., penalty='l1', solver='liblinear',
                        class_weight='balanced', random_state=7, max_iter=3000)
                    classifier.fit(scaler.transform(X[selected][train, :, time]), y[selected][train])
                    expected = roc_auc_score(y[selected][test], classifier.decision_function(
                        scaler.transform(X[selected][test, :, time])))
                    self.assertAlmostEqual(result['scores_test_raw'][repeat, time], expected)
            np.testing.assert_allclose(result['scores_test_mean'], result['scores_test_raw'].mean(axis=0))

    def test_other_domain_cannot_affect_selected_fits(self):
        data = synthetic()
        X = data['epochs'].get_data(copy=True)
        domains = self.m.classify_domains(data['epochs'], data['beh_aligned'], 'sub18', 's1')
        y = np.tile([0, 1], 20)
        kwargs = dict(n_splits=3, test_size=.2, random_state=7, n_jobs=1)
        first = self.m.run_within_decoding(X, y, domains, data['epochs'].times, 'dot', **kwargs)
        X[domains == 'line'] = np.random.RandomState(99).normal(1e6, 1e5, size=(20, 2, 3))
        y[domains == 'line'] = 0
        second = self.m.run_within_decoding(X, y, domains, data['epochs'].times, 'dot', **kwargs)
        np.testing.assert_array_equal(first['scores_test_raw'], second['scores_test_raw'])
        np.testing.assert_array_equal(first['train_indices'], second['train_indices'])
        np.testing.assert_array_equal(first['test_indices'], second['test_indices'])

    def test_short_unbalanced_and_single_class_conditions_skip(self):
        for selected_y, test_size in [([0, 1], .2), ([0, 0, 0, 1, 1], .2),
                                      ([0]*9 + [1], .2), ([0]*10, .2),
                                      ([0, 0, 1, 1], .95), ([0]*18 + [1, 1], .2)]:
            labels = np.r_[selected_y, [0, 1]]
            domains = np.array(['dot'] * len(selected_y) + ['line', 'line'])
            with self.subTest(labels=selected_y, test_size=test_size):
                with self.assertRaises(self.m.InsufficientTrials):
                    self.m.run_within_decoding(np.ones((len(labels), 2, 3)), labels,
                        domains, np.arange(3.), 'dot', n_splits=4, n_jobs=1,
                        test_size=test_size, random_state=7)

    def test_provenance_rejects_conflicting_markers_or_identity(self):
        for subject in ('sub18', 'sub19'):
            for lock in ('s1', 's2'):
                data = synthetic(subject, lock)
                domains = self.m.classify_domains(data['epochs'], data['beh_aligned'], subject, lock)
                first = 'dot' if (subject == 'sub18') != (lock == 's2') else 'line'
                self.assertEqual(set(domains[:20]), {first})
                self.assertNotEqual(domains[0], domains[-1])
        for field, value in [('s1_code', 21), ('s1_code', 99), ('subject', 'sub99'),
                             ('session', 4), ('trial_key', 'wrong'), ('lock', 's2')]:
            data = synthetic()
            data['epochs'].metadata.loc[0, field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.m.classify_domains(data['epochs'], data['beh_aligned'], 'sub18', 's1')
        data = synthetic()
        data['epochs'].events[0, 2] = 21
        with self.assertRaises(ValueError):
            self.m.classify_domains(data['epochs'], data['beh_aligned'], 'sub18', 's1')

    def test_saved_schema_selected_metadata_and_equality_labels_for_both_stages(self):
        required = {'schema_version', 'analysis_kind', 'category', 'sub', 'load_data',
            'decode_type', 'domain', 'decode_method', 'task_stage', 'n_splits', 'test_size',
            'train_fraction', 'sampling_scheme', 'random_state', 'n_jobs', 'logreg_c',
            'penalty', 'solver', 'class_weight', 'max_iter', 'preprocessing_schema',
            'baseline', 'crop', 'resample_hz', 'label_rule', 'w1', 'ch_names', 'times',
            'scores_test_raw', 'scores_test_mean', 'y', 'abs1', 'trial_codes',
            'trial_keys', 'trial_sessions', 'selected_indices', 'original_n_trials',
            'train_indices', 'test_indices'}
        for lock in ('s1', 's2'):
            for domain in ('dot', 'line'):
                with self.subTest(lock=lock, domain=domain), tempfile.TemporaryDirectory() as name:
                    data = synthetic(lock=lock)
                    with patch.object(self.m, 'load_data_for_request', return_value=data):
                        result = self.m.main(['--project-root', name, '--subject', 'sub18',
                            '--load-data', lock, '--decode-type', 'w1', '--domain', domain,
                            '--n-splits', '2', '--n-jobs', '1'])
                    core = f'sub18_{lock}_w1_{domain}_sliding'
                    out = Path(name) / f'results/decoding_dot_line_within_{CATEGORY}/sub18'
                    with np.load(out / f'{core}_scores_{CATEGORY}.npz', allow_pickle=False) as saved:
                        self.assertTrue(required.issubset(saved.files), required - set(saved.files))
                        self.assertEqual(saved['schema_version'].item(), 1)
                        self.assertEqual(saved['analysis_kind'].item(), 'dot_line_within_decoding')
                        self.assertEqual(saved['category'].item(), CATEGORY)
                        self.assertEqual(saved['task_stage'].item(), 'task2' if lock == 's2' else 'task1')
                        self.assertEqual(saved['label_rule'].item(), 'abs1 >= subject_w1')
                        self.assertEqual(saved['sampling_scheme'].item(), 'stratified_within_domain_shuffle_split')
                        self.assertAlmostEqual(saved['train_fraction'].item(), .8)
                        selected = saved['selected_indices']
                        expected_y = np.tile([0, 1], 20)[selected]
                        np.testing.assert_array_equal(saved['y'], expected_y)
                        np.testing.assert_array_equal(saved['y'], saved['abs1'] >= saved['w1'])
                        np.testing.assert_array_equal(saved['trial_keys'], data['epochs'].metadata['trial_key'].to_numpy()[selected])
                        np.testing.assert_array_equal(saved['trial_sessions'], data['beh_aligned']['_eeg_session'].to_numpy()[selected])
                        code_col = 's2_code' if lock == 's2' else 's1_code'
                        np.testing.assert_array_equal(saved['trial_codes'], data['epochs'].metadata[code_col].to_numpy()[selected])
                        np.testing.assert_array_equal(saved['scores_test_raw'], result['scores_test_raw'])
                    audit = pd.read_csv(out / f'{core}_trials_{CATEGORY}.csv')
                    self.assertEqual(len(audit), 20)
                    self.assertEqual(set(audit['domain']), {domain})
                    np.testing.assert_array_equal(audit['global_trial_index'], selected)
                    self.assertTrue((Path(name) / f'figures/decoding_dot_line_within_{CATEGORY}/sub18/{core}_{CATEGORY}.png').is_file())
                    self.assertEqual(json.loads((out / f'{core}_status_{CATEGORY}.json').read_text())['status'], 'complete')

    def test_skipped_failed_or_invalid_rerun_removes_only_exact_stale_outputs(self):
        with tempfile.TemporaryDirectory() as name:
            args = ['--project-root', name, '--subject', 'sub18', '--load-data', 's1',
                    '--decode-type', 'w1', '--domain', 'dot', '--n-splits', '2', '--n-jobs', '1']
            out = Path(name) / f'results/decoding_dot_line_within_{CATEGORY}/sub18'
            fig = Path(name) / f'figures/decoding_dot_line_within_{CATEGORY}/sub18'
            out.mkdir(parents=True)
            fig.mkdir(parents=True)
            core = 'sub18_s1_w1_dot_sliding'
            artifacts = [out / f'{core}_scores_{CATEGORY}.npz',
                         out / f'{core}_trials_{CATEGORY}.csv', fig / f'{core}_{CATEGORY}.png']
            keep = out / f'sub18_s1_w1_line_sliding_scores_{CATEGORY}.npz'
            keep.write_bytes(b'other condition')
            for outcome in ('skipped', 'failed', 'invalid'):
                for path in artifacts:
                    path.write_bytes(b'stale')
                data = synthetic()
                data['beh_aligned']['abs1'] = .5
                if outcome == 'skipped':
                    with patch.object(self.m, 'load_data_for_request', return_value=data):
                        self.assertIsNone(self.m.main(args))
                elif outcome == 'failed':
                    with patch.object(self.m, 'load_data_for_request', side_effect=FileNotFoundError('missing EEG')):
                        with self.assertRaises(FileNotFoundError):
                            self.m.main(args)
                else:
                    with self.assertRaises(ValueError):
                        self.m.main(args + ['--n-splits', '0'])
                self.assertTrue(all(not path.exists() for path in artifacts))
                state = json.loads((out / f'{core}_status_{CATEGORY}.json').read_text())['status']
                self.assertEqual(state, 'skipped' if outcome == 'skipped' else 'failed')
                self.assertEqual(keep.read_bytes(), b'other condition')

    def test_category_dependencies_and_reader_source_paths_stay_isolated(self):
        self.assertEqual(self.m.CATEGORY, CATEGORY)
        self.assertEqual(Path(self.m.CS.CLEAN_EEG_ROOT).name, 'clean_' + CATEGORY)
        original = sys.modules.get('common_settings')
        other = 'nondiscrete' if CATEGORY == 'discrete' else 'discrete'
        other_path = ROOT.parent / ('3.decoding_' + other) / '42.0.single_subject_dot_line_within_decoding.py'
        other_module = load_single(other_path, 'other_within_category')
        self.assertIsNot(other_module.CS, self.m.CS)
        self.assertIs(other_module.utils.CS, other_module.CS)
        self.assertIs(self.m.utils.CS, self.m.CS)
        self.assertIs(sys.modules.get('common_settings'), original)
        data = synthetic()
        request = self.m.utils.resolve_decoding_request('sub18', 's1', 'w1', 'sliding')
        with tempfile.TemporaryDirectory() as name:
            with patch.object(self.m.utils, 'read_behavior', return_value=data['beh_aligned']), \
                 patch.object(self.m.utils, 'read_fit_par', return_value=pd.DataFrame()), \
                 patch.object(self.m.utils, 'get_subject_w1', return_value=1.), \
                 patch.object(self.m.utils, 'read_selected_session_epochs',
                    return_value=(data['epochs'], data['beh_aligned'])) as reader:
                result = self.m.load_data_for_request('sub18', request, Path(name))
            self.assertEqual(reader.call_args.args[0], Path(name) / f'data/clean_{CATEGORY}/sub18')
            self.assertEqual(result['w1'], 1.)

    def test_failure_after_score_save_removes_partial_results(self):
        with tempfile.TemporaryDirectory() as name:
            with patch.object(self.m, 'load_data_for_request', return_value=synthetic()), \
                 patch.object(self.m, '_plot', side_effect=OSError('figure write failed')):
                with self.assertRaises(OSError):
                    self.m.main(['--project-root', name, '--subject', 'sub18',
                        '--load-data', 's1', '--domain', 'dot', '--n-splits', '2', '--n-jobs', '1'])
            out = Path(name) / f'results/decoding_dot_line_within_{CATEGORY}/sub18'
            self.assertFalse(list(out.glob('*_scores_*.npz')))
            self.assertFalse(list(out.glob('*_trials_*.csv')))
            status_path = out / f'sub18_s1_w1_dot_sliding_status_{CATEGORY}.json'
            self.assertEqual(json.loads(status_path.read_text())['status'], 'failed')

    def test_scalar_time_axis_is_rejected_as_invalid_data(self):
        with self.assertRaises(ValueError):
            self.m.run_within_decoding(np.ones((10, 2, 3)), np.tile([0, 1], 5),
                np.array(['dot'] * 10), np.array(.1), 'dot', n_splits=1, n_jobs=1)

    def test_invalid_subject_is_rejected_before_any_output_path_is_created(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name) / 'project'
            escaped = Path(name) / 'escaped'
            for subject in (str(escaped), '..\\..\\..\\escaped', 42, None):
                args = self.m.build_arg_parser().parse_args([])
                args.subject = subject
                args.project_root = root
                with self.subTest(subject=subject), self.assertRaises(ValueError):
                    self.m.run_subject(args)
                self.assertFalse(root.exists())
                self.assertFalse(escaped.exists())

    def test_loading_within_does_not_replace_cross_private_dependency_modules(self):
        cross = load_single(ROOT / '38.0.single_subject_dot_line_cross_decoding.py',
                            'cross_private_namespace')
        before = {name: module for name, module in sys.modules.items()
                  if module is cross.CS or module is cross.utils}
        load_single(name='reload_within_namespace')
        self.assertTrue(before)
        for name, module in before.items():
            self.assertIs(sys.modules[name], module)

    def test_only_requested_stages_w1_and_sliding_are_accepted(self):
        parser = self.m.build_arg_parser()
        defaults = parser.parse_args([])
        self.assertEqual((defaults.subject, defaults.load_data, defaults.decode_type,
                          defaults.domain, defaults.decode_method),
                         ('sub18', 's1', 'w1', 'dot', 'sliding'))
        for change in (dict(load_data='r1'), dict(decode_type='acc1'),
                       dict(decode_method='generalization'), dict(domain='other')):
            args = parser.parse_args([])
            with tempfile.TemporaryDirectory() as name:
                args.project_root = Path(name)
                for key, value in change.items():
                    setattr(args, key, value)
                with self.assertRaises(ValueError):
                    self.m.run_subject(args)


if __name__ == '__main__':
    unittest.main()
