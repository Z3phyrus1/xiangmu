"""Real small fits and cache provenance for other-subject dot/line transfer."""
import importlib.util
import json
from pathlib import Path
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
CATEGORY = ROOT.name.replace('3.decoding_', '')


def load_core():
    spec = importlib.util.spec_from_file_location('loso_core_' + CATEGORY,
        ROOT / '44.0.cross_subject_dot_line_loso.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def records():
    result = {}
    for i in range(3):
        subject = 'sub' + str(i + 1)
        y = np.tile([0, 1], 12)
        X = np.random.RandomState(10 + i).normal(size=(24, 2, 3))
        X[:, 0] += y[:, None] * 1.5
        X[:, 1] += i * 5
        result[subject] = dict(X=X, y=y, domains=np.repeat(['dot', 'line'], 12),
            sessions=np.repeat(['sess1', 'sess2'], 12),
            trial_keys=np.asarray([subject + ':trial:' + str(j) for j in range(24)]),
            times=np.asarray([-.01, 0., .01]), ch_names=np.asarray(['Cz', 'Pz']))
    return result


def loaded_subject(subject, request, root):
    record = records()[subject]
    sid = int(subject[3:])
    sessions = np.repeat([1, 2], 12)
    trials = np.tile(np.arange(12), 2)
    is_dot = (sid + sessions) % 2 == 1
    if request['load_data'] == 's2':
        is_dot = ~is_dot
    codes = np.where(is_dot, 11, 21) + record['y']
    keys = np.asarray([subject + ':sess' + str(s) + ':record:' + str(t)
                       for s, t in zip(sessions, trials)])
    md = pd.DataFrame(dict(subject=subject, session=sessions, lock=request['load_data'],
        trial_id=trials, trial_key=keys))
    md['s2_code' if request['load_data'] == 's2' else 's1_code'] = codes
    events = np.column_stack([np.arange(24) * 5, np.zeros(24, int), codes])
    epochs = mne.EpochsArray(record['X'], mne.create_info(['Cz', 'Pz'], 100, 'eeg'),
        events=events, metadata=md, tmin=-.01, verbose=False)
    behavior = pd.DataFrame(dict(id=sid, id_sess=[str(sid) + '_' + str(s) for s in sessions],
        _eeg_session=['sess' + str(s) for s in sessions], _epoch_trial_id=trials,
        _epoch_trial_key=keys, abs1=np.where(record['y'], 1., .5)))
    return dict(epochs=epochs, beh_aligned=behavior, w1=1.)


class LosoCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_core()

    def test_changed_manifest_cannot_replace_validated_cohort_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(self.m, 'load_data_for_request', side_effect=loaded_subject):
                path = self.m.prepare_cohort(directory, ['sub1', 'sub2', 'sub3'], 's1')
                first = self.m.read_cohort(path)
                self.m.prepare_cohort(directory, ['sub1', 'sub2', 'sub3'], 's1', random_state=8)
            self.assertNotEqual(first['cohort_id'], self.m.read_cohort(path)['cohort_id'])
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.m.load_cohort_records(first, verify_files=False)

    def test_all_other_people_source_and_manual_train_only_scaler(self):
        data = records()
        for direction in ('dot_to_line', 'line_to_dot'):
            result = self.m.run_loso_fold(data, 'sub2', direction, n_jobs=1, random_state=7)
            source, target = direction.split('_to_')
            train_people = ['sub1', 'sub3']
            indices = np.flatnonzero(data['sub1']['domains'] == source)
            target_indices = np.flatnonzero(data['sub2']['domains'] == target)
            self.assertEqual(result['status'], 'done')
            np.testing.assert_array_equal(result['train_subjects'], train_people)
            self.assertEqual(len(result['train_y']), 24)
            self.assertNotIn('sub2', result['train_trial_subjects'])
            np.testing.assert_array_equal(result['train_indices'], np.tile(indices, 2))
            np.testing.assert_array_equal(result['target_indices'], target_indices)
            train_X = np.concatenate([data[s]['X'][indices] for s in train_people])
            train_y = np.concatenate([data[s]['y'][indices] for s in train_people])
            target_X = data['sub2']['X'][target_indices]
            for t in range(3):
                scaler = StandardScaler().fit(train_X[:, :, t])
                model = LogisticRegression(C=1., solver='liblinear', penalty='l1',
                    class_weight='balanced', random_state=7, max_iter=3000)
                model.fit(scaler.transform(train_X[:, :, t]), train_y)
                decision = model.decision_function(scaler.transform(target_X[:, :, t]))
                np.testing.assert_allclose(result['target_decision'][:, t], decision)
                self.assertAlmostEqual(result['scores_test_mean'][t],
                    roc_auc_score(result['target_y'], decision))

    def test_unused_domains_and_target_labels_never_change_fitted_margins(self):
        data = records()
        first = self.m.run_loso_fold(data, 'sub2', 'dot_to_line', n_jobs=1)
        for subject in ('sub1', 'sub3'):
            data[subject]['X'][12:] = 1e8
            data[subject]['y'][12:] = 0
        data['sub2']['X'][:12] = -1e8
        data['sub2']['y'][12:] = 1 - data['sub2']['y'][12:]
        second = self.m.run_loso_fold(data, 'sub2', 'dot_to_line', n_jobs=1)
        np.testing.assert_array_equal(first['target_decision'], second['target_decision'])

    def test_singleclass_skips_but_bad_identity_channels_times_fail(self):
        data = records()
        data['sub2']['y'][12:] = 0
        result = self.m.run_loso_fold(data, 'sub2', 'dot_to_line', n_jobs=1)
        self.assertEqual(result['status'], 'skipped')
        self.assertEqual(len(result['target_trial_keys']), 12)
        self.assertEqual(len(result['train_y']), 24)
        for key, value in [('ch_names', ['Pz', 'Cz']), ('times', [-.01, 0, .02]),
                           ('trial_keys', ['duplicate'] * 24)]:
            data = records()
            data['sub3'][key] = np.asarray(value)
            with self.assertRaises(ValueError):
                self.m.run_loso_fold(data, 'sub2', 'dot_to_line', n_jobs=1)
        data = records()
        data['sub1']['y'][:12] = 0
        data['sub3']['y'][:12] = 0
        self.assertEqual(self.m.run_loso_fold(data, 'sub2', 'dot_to_line',
            n_jobs=1)['status'], 'skipped')

    def test_preparation_rejects_bad_threshold_label_and_different_time_grid(self):
        for broken in ('threshold', 'time'):
            def invalid(subject, request, root):
                loaded = loaded_subject(subject, request, root)
                if subject == 'sub3' and broken == 'threshold':
                    loaded['beh_aligned'].loc[0, 'abs1'] = np.nan
                if subject == 'sub3' and broken == 'time':
                    loaded['epochs'].shift_time(.01, relative=True)
                return loaded
            with tempfile.TemporaryDirectory() as tmp:
                with patch.object(self.m, 'load_data_for_request', side_effect=invalid):
                    with self.assertRaises(ValueError):
                        self.m.prepare_cohort(tmp, ['sub1', 'sub2', 'sub3'], 's1')
                self.assertFalse(self.m.cohort_path(tmp, 's1').exists())

    def test_preparation_boundary_cache_hash_and_fold_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(self.m, 'load_data_for_request', side_effect=loaded_subject):
                path = self.m.prepare_cohort(tmp, ['sub1', 'sub2', 'sub3'], 's1')
            manifest = self.m.read_cohort(path)
            self.assertEqual(manifest['subjects'], ['sub1', 'sub2', 'sub3'])
            cached = self.m.load_cohort_records(manifest)
            np.testing.assert_array_equal(cached['sub1']['y'],
                (cached['sub1']['abs1'] >= cached['sub1']['w1']).astype(int))
            for key, invalid_value in [('times', [0, 0, 1]),
                                       ('preprocessing', {'preprocessing_schema': 'old-v1'})]:
                malformed = dict(manifest)
                malformed.pop('_path')
                malformed[key] = invalid_value
                malformed['cohort_id'] = self.m._cohort_id(malformed)
                other = path.parent / 'malformed.json'
                other.write_text(json.dumps(malformed), encoding='utf-8')
                with self.assertRaises(ValueError):
                    self.m.read_cohort(other, verify_files=False)
            args = self.m.build_arg_parser().parse_args(['--subject', 'sub2', '--cohort-file',
                str(path), '--project-root', tmp, '--n-jobs', '1'])
            self.m.run_subject(args)
            with np.load(self.m.fold_path(tmp, 'sub2', 's1', 'dot_to_line'),
                         allow_pickle=False) as saved:
                self.assertEqual(saved['cohort_id'].item(), manifest['cohort_id'])
                self.assertEqual(saved['status'].item(), 'done')
                self.assertEqual(saved['decode_type'].item(), 'w1')
                self.assertEqual(len(saved['train_trial_keys']), 24)
            raw = json.loads(path.read_text(encoding='utf-8'))
            raw['subjects'].reverse()
            path.write_text(json.dumps(raw), encoding='utf-8')
            with self.assertRaises(ValueError):
                self.m.read_cohort(path)

    def test_channel_intersection_and_singleclass_saved(self):
        def varied(subject, request, root):
            loaded = loaded_subject(subject, request, root)
            if subject == 'sub2':
                loaded['epochs'].reorder_channels(['Pz', 'Cz'])
                loaded['beh_aligned']['abs1'] = .5
            if subject == 'sub3':
                loaded['epochs'].drop_channels(['Pz'])
            return loaded
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(self.m, 'load_data_for_request', side_effect=varied):
                path = self.m.prepare_cohort(tmp, ['sub1', 'sub2', 'sub3'], 's2')
            manifest = self.m.read_cohort(path)
            self.assertEqual(manifest['ch_names'], ['Cz'])
            cached = self.m.load_cohort_records(manifest)
            other_fold = self.m.run_loso_fold(cached, 'sub1', 'dot_to_line', n_jobs=1)
            self.assertEqual(other_fold['status'], 'done')
            self.assertIn('sub2', other_fold['train_subjects'])
            self.assertEqual(np.count_nonzero(other_fold['train_trial_subjects'] == 'sub2'), 12)
            args = self.m.build_arg_parser().parse_args(['--subject', 'sub2', '--load-data',
                's2', '--cohort-file', str(path), '--project-root', tmp, '--n-jobs', '1'])
            self.m.run_subject(args)
            output = self.m.fold_path(tmp, 'sub2', 's2', 'dot_to_line')
            with np.load(output, allow_pickle=False) as saved:
                self.assertEqual(saved['status'].item(), 'skipped')
                self.assertIn('single-class', saved['reason'].item())
                self.assertEqual(len(saved['train_y']), 24)
            subject_file = path.parent / manifest['subject_files']['sub1']['file']
            with subject_file.open('ab') as stream:
                stream.write(b'corruption')
            with self.assertRaises(ValueError):
                self.m.read_cohort(path)


if __name__ == '__main__':
    unittest.main()
