"""Synthetic trial provenance and real fixed-parameter fits, no real EEG writes."""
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
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_single():
    path = ROOT / '24.0.single_subject_dot_line_cross_decoding.py'
    spec = importlib.util.spec_from_file_location('dot_line_single_test', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def synthetic(subject='sub18', lock='s1'):
    sessions = np.repeat([1, 2], 20)
    trials = np.tile(np.arange(20), 2)
    y = np.tile([0, 1], 20)
    sid = int(subject[3:])
    is_dot = (sid + sessions) % 2 == 1
    s1 = np.where(is_dot, 11, 21) + y
    s2 = np.where(is_dot, 21, 11) + y
    keys = [f'{subject}:sess{s}:record{s}:{i}' for s, i in zip(sessions, trials)]
    md = pd.DataFrame(dict(subject=subject, session=sessions, lock=lock,
                           trial_id=trials, trial_key=keys, s1_code=s1, s2_code=s2))
    X = np.random.RandomState(25).normal(size=(40, 2, 3))
    X[:, 0] += y[:, None] * 1.5
    # Large target offset catches a scaler fitted on all source+target data.
    X[20:] += 8
    event_codes = s2 if lock == 's2' else (s1 if lock == 's1' else 1+y)
    events = np.column_stack([np.arange(40)*5, np.zeros(40, dtype=int), event_codes])
    epochs = mne.EpochsArray(X, mne.create_info(['Cz', 'Pz'], 100, 'eeg'),
                             events=events, metadata=md, tmin=0, verbose=False)
    beh = pd.DataFrame(dict(id=sid, id_sess=[f'{sid}_{s}' for s in sessions],
                            _eeg_session=[f'sess{s}' for s in sessions],
                            _epoch_trial_id=trials, _epoch_trial_key=keys,
                            acc1=y, acc2=1-y, abs1=np.where(y, .5, 1.5)))
    return dict(subject=subject, epochs=epochs, beh_aligned=beh, w1=1.,
                behavior_sessions=[f'{sid}_1', f'{sid}_2'], keep_sessions=['sess1', 'sess2'])


class DotLineSingleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_single()

    def test_markers_follow_stage_and_subject_counterbalancing(self):
        for subject in ('sub18', 'sub19'):
            for lock in ('s1', 'r1', 's2'):
                with self.subTest(subject=subject, lock=lock):
                    data = synthetic(subject, lock)
                    domains = self.m.classify_domains(data['epochs'], data['beh_aligned'], subject, lock)
                    first = 'dot' if (subject == 'sub18') != (lock == 's2') else 'line'
                    np.testing.assert_array_equal(domains[:20], np.repeat(first, 20))
                    self.assertNotEqual(domains[0], domains[-1])

    def test_conflicting_marker_session_or_trial_pairing_is_rejected(self):
        for field, value in [('s1_code', 21), ('s1_code', 99), ('subject', 'sub99'),
                             ('session', 4), ('trial_key', 'wrong'), ('lock', 's2')]:
            with self.subTest(field=field):
                data = synthetic()
                data['epochs'].metadata.loc[0, field] = value
                with self.assertRaises(ValueError):
                    self.m.classify_domains(data['epochs'], data['beh_aligned'], 'sub18', 's1')

    def test_source_80_20_and_whole_target_share_one_train_only_model(self):
        data = synthetic()
        X = data['epochs'].get_data(copy=True)
        y = data['beh_aligned']['acc1'].to_numpy()
        domains = self.m.classify_domains(data['epochs'], data['beh_aligned'], 'sub18', 's1')
        for direction in ('dot_to_line', 'line_to_dot'):
            result = self.m.run_cross_decoding(X, y, domains, data['epochs'].times,
                direction, n_splits=3, test_size=.2, random_state=7, n_jobs=1,
                c_value=1., max_iter=3000)
            self.assertEqual(result['train_indices'].shape, (3, 16))
            self.assertEqual(result['validation_indices'].shape, (3, 4))
            self.assertEqual(result['test_indices'].shape, (20,))
            source = direction.split('_to_')[0]
            for i, (tr, va) in enumerate(zip(result['train_indices'], result['validation_indices'])):
                self.assertTrue(np.all(domains[tr] == source))
                self.assertFalse(set(tr) & set(va))
                self.assertFalse(set(tr) & set(result['test_indices']))
                for t in range(3):
                    scaler = StandardScaler().fit(X[tr, :, t])
                    clf = LogisticRegression(C=1., penalty='l1', solver='liblinear',
                        class_weight='balanced', random_state=7, max_iter=3000)
                    clf.fit(scaler.transform(X[tr, :, t]), y[tr])
                    for key, idx in [('validation', va), ('test', result['test_indices'])]:
                        expected = roc_auc_score(y[idx], clf.decision_function(scaler.transform(X[idx, :, t])))
                        self.assertAlmostEqual(result[f'scores_{key}_raw'][i, t], expected)

    def test_single_class_and_insufficient_strata_are_explicit_skips(self):
        X = np.ones((20, 2, 3))
        domains = np.repeat(['dot', 'line'], 10)
        for y in (np.zeros(20), np.r_[np.zeros(9), 1, np.tile([0, 1], 5)]):
            with self.assertRaises(self.m.InsufficientTrials):
                self.m.run_cross_decoding(X, y, domains, np.arange(3.), 'dot_to_line',
                    n_splits=2, test_size=.2, random_state=7, n_jobs=1,
                    c_value=1., max_iter=3000)

    def test_epoch_events_and_jointly_mislabeled_trial_keys_are_rejected(self):
        data = synthetic()
        data['epochs'].events[0, 2] = 21
        with self.assertRaises(ValueError):
            self.m.classify_domains(data['epochs'], data['beh_aligned'], 'sub18', 's1')
        data = synthetic()
        data['epochs'].metadata.loc[0, 'trial_key'] = 'sub99:sess1:record1:0'
        data['beh_aligned'].loc[0, '_epoch_trial_key'] = 'sub99:sess1:record1:0'
        with self.assertRaises(ValueError):
            self.m.classify_domains(data['epochs'], data['beh_aligned'], 'sub18', 's1')

    def test_entry_saves_trial_audit_and_group_compatible_scores(self):
        with tempfile.TemporaryDirectory() as name:
            with patch.object(self.m, 'load_data_for_request', return_value=synthetic()):
                result = self.m.main(['--subject', 'sub18', '--load-data', 's1',
                    '--decode-type', 'acc1', '--direction', 'dot_to_line',
                    '--project-root', name, '--n-splits', '2', '--n-jobs', '1'])
            prefix = 'sub18_s1_acc1_dot_to_line_sliding'
            out = Path(name) / 'results/decoding_dot_line_cross/sub18'
            with np.load(out / (prefix + '_scores.npz'), allow_pickle=False) as f:
                self.assertEqual(f['scores_test_raw'].shape, (2, 3))
                np.testing.assert_allclose(f['scores_test_mean'], result['scores_test_raw'].mean(axis=0))
                self.assertEqual(f['task_stage'].item(), 'task1')
            audit = pd.read_csv(out / (prefix + '_trials.csv'))
            self.assertEqual(len(audit), 40)
            self.assertEqual(set(audit['domain']), {'dot', 'line'})
            self.assertTrue((Path(name) / 'figures/decoding_dot_line_cross/sub18' / (prefix + '.png')).is_file())

    def test_skipped_or_failed_rerun_marks_old_score_unusable(self):
        with tempfile.TemporaryDirectory() as name:
            args = ['--project-root', name, '--subject', 'sub18', '--load-data', 's1',
                    '--decode-type', 'acc1', '--direction', 'dot_to_line',
                    '--n-splits', '2', '--n-jobs', '1']
            out = Path(name) / 'results/decoding_dot_line_cross/sub18'
            out.mkdir(parents=True)
            prefix = 'sub18_s1_acc1_dot_to_line_sliding'
            old = out / (prefix + '_scores.npz')
            old.write_bytes(b'old artifact')
            data = synthetic()
            data['beh_aligned']['acc1'] = 0
            with patch.object(self.m, 'load_data_for_request', return_value=data):
                self.assertIsNone(self.m.main(args))
            status = out / (prefix + '_status.json')
            self.assertEqual(json.loads(status.read_text())['status'], 'skipped')
            self.assertEqual(old.read_bytes(), b'old artifact')
            with patch.object(self.m, 'load_data_for_request', side_effect=FileNotFoundError('missing EEG')):
                with self.assertRaises(FileNotFoundError):
                    self.m.main(args)
            self.assertEqual(json.loads(status.read_text())['status'], 'failed')

    def test_real_generator_and_group_consume_single_outputs(self):
        def load(path, name):
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
        generator = load(ROOT / '24.1.generate_jobs_dot_line_cross_decoding.py', 'dot_line_generator_integration')
        group = load(ROOT / '25.0.group_dot_line_cross_decoding_cluster.py', 'dot_line_group_integration')
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            with patch.multiple(generator, n_splits=2, n_jobs=1):
                bundle = generator.generate_subject_bundle(['sub18'], root / 'jobs')
            for path in sorted(bundle.glob('decode_*.py')):
                mod = load(path, 'integration_' + path.stem)
                def data_loader(subject, request, project_root):
                    return synthetic(subject, request['load_data'])
                with patch.object(mod, 'load_data_for_request', side_effect=data_loader):
                    result = mod.main(['--project-root', name])
                self.assertIn(result['direction'], path.stem)
                self.assertIn(result['load_data'], path.stem)
                self.assertIn(result['decode_type'], path.stem)
            for lock in ('s1', 's2'):
                for target in ('acc1', 'acc2', 'w1'):
                    for transfer in ('dot_to_line', 'line_to_dot'):
                        data = group.collect_condition(root / 'results/decoding_dot_line_cross', lock, target, transfer)
                        self.assertEqual(data['subjects'], ['sub18'], data['rejected'])
            for subject in ('sub19', 'sub20'):
                with patch.object(self.m, 'load_data_for_request', return_value=synthetic(subject)):
                    self.m.main(['--subject', subject, '--project-root', name,
                        '--load-data', 's1', '--decode-type', 'acc1', '--direction', 'dot_to_line',
                        '--n-splits', '2', '--n-jobs', '1'])
            result = group.analyze_condition(root / 'results/decoding_dot_line_cross',
                root / 'results/group_dot_line_cross', root / 'figures/group_dot_line_cross',
                's1', 'acc1', 'dot_to_line', n_permutations=16)
            self.assertEqual(result['n_subjects'], 3)
            self.assertEqual(result['test_curves'].shape, (3, 3))


if __name__ == '__main__':
    unittest.main()
