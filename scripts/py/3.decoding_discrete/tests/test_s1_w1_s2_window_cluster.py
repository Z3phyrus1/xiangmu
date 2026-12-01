"""Independent-subject full w1 matrix comparisons use the actual MNE API."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CATEGORY = ROOT.name.split('3.decoding_', 1)[1]
SCRIPT = ROOT / '36.0.group_s1_w1_to_s2_window_cluster.py'
DIRECTIONS = ('s1_to_r1', 's1_to_s2', 'r1_to_s2')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixture_values(category='discrete', direction='s1_to_s2', n_subjects=8, offset=None):
    """Complete formal group/provenance fixture; every numerical EEG score is synthetic."""
    if offset is None:
        offset = 1 if category == 'discrete' else 101
    train_lock, test_lock = direction.split('_to_')
    condition = direction + '_w1_all_all'
    train, test = np.arange(-2, 3) / 100., np.arange(-3, 4) / 100.
    rng = np.random.RandomState(83 + offset)
    matrices = .52 + rng.normal(0., .012, (n_subjects, len(train), len(test)))
    if category == 'discrete':
        matrices[:, :2, :3] += .055
        matrices[:, 3:, 4:] -= .055
    subjects = np.asarray(['sub%d' % (i + offset) for i in range(n_subjects)])
    spec = dict(chance_level=.5, condition=condition, family='standard',
        label_definition='abs1 >= sub2.w1', lock=train_lock, min_class_n=2,
        model_kind='fixed_logreg', scoring='roc_auc', seed_offset=0,
        session_set='all', source='3.0.server_single_subject_decoding_all.py',
        subset='all', target='w1', test_lock=test_lock, train_lock=train_lock)
    metadata = dict(spec, category=category, n_splits=2, random_state=12345,
        cv_kind='StratifiedShuffleSplit', test_size=.2, ch_names=['C3', 'C4'],
        model_json=json.dumps(dict(estimator='LogisticRegression', penalty='l1',
        C=1., class_weight='balanced', max_iter=3000)))
    for side in ('train', 'test'):
        metadata.update({side + '_baseline': [-1.2, 0.], side + '_baseline_applied': True,
            side + '_crop': [-.5, .3], side + '_resample_hz': 100.,
            side + '_preprocessing_schema': 's1-common-mean-v2'})
    records = []
    for subject in subjects:
        record = dict(subject=str(subject), file='/synthetic/' + subject + '.npz',
            sha256='a' * 64, metadata=copy.deepcopy(metadata),
            input_fingerprint='joined-' + subject, train_input_fingerprint='train-' + subject,
            test_input_fingerprint='test-' + subject, n_trials=10,
            trial_keys=[subject + ':session1:' + str(i) for i in range(10)],
            trial_indices=list(range(10)), labels=[0, 1] * 5,
            train_indices=[[0, 1, 2, 3, 4, 5, 6, 7]] * 2,
            test_indices=[[8, 9]] * 2, n_jobs=1, convergence_warning_count=0,
            convergence_warning_counts=[[0] * len(train)] * 2, warning_records=[],
            behavior_sessions=[1], eeg_sessions=[1], input_metadata={})
        for side in ('train', 'test'):
            record[side + '_input_metadata'] = dict(baseline=[-1.2, 0.], baseline_applied=True,
                crop=[-.5, .3], crop_tolerance_s=.0051, resample_hz=100.,
                preprocessing_schema='s1-common-mean-v2', behavior_source='/synthetic/behavior.txt',
                source='/synthetic/epochs.fif')
        records.append(json.dumps(record))
    return dict(schema='functional-cross-lock-group-v1', category=category,
        status='done', error='', reason='', condition=condition, family='standard',
        train_lock=train_lock, test_lock=test_lock, target='w1', scoring='roc_auc',
        chance_level=.5, subjects=subjects, subject_means=matrices,
        scores_mean=matrices.mean(axis=0), scores_sem=matrices.std(axis=0, ddof=1) / np.sqrt(n_subjects),
        train_times=train, test_times=test, metadata_json=json.dumps(metadata),
        spec_json=json.dumps(spec), subject_provenance_json=np.asarray(records),
        excluded_json=json.dumps([dict(subject='sub999', reason='synthetic original exclusion')]))


def save_fixture(path, values=None, **changes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = fixture_values() if values is None else copy.deepcopy(values)
    values.update(changes)
    np.savez_compressed(str(path), **values)
    return path


def formal_path(root, category, direction):
    condition = direction + '_w1_all_all'
    return Path(root) / 'standard' / 'cross_lock' / condition / (condition + '_group_cross_generalization_' + category + '.npz')


class DiscreteMatrixTests(unittest.TestCase):
    def setUp(self):
        import sys
        sys.path.insert(0, str(ROOT))
        spec = importlib.util.spec_from_file_location('discrete_matrix_test', SCRIPT)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_loader_preserves_discrete_cohort_and_rejects_other_category(self):
        values = fixture_values()
        path = save_fixture(self.root / 'input.npz', values)
        group = self.module.load_group_result(path, 'discrete', 's1_to_s2')
        np.testing.assert_array_equal(group['subject_means'], values['subject_means'])
        with self.assertRaises(ValueError):
            self.module.load_group_result(path, 'nondiscrete', 's1_to_s2')

    def test_one_sample_mne_matches_shared_matrix_test(self):
        from temporal_group import run_cluster_test
        values = fixture_values()['subject_means']
        options = dict(n_permutations=32, random_state=19, n_jobs=1)
        wanted = run_cluster_test(values, .5, tail=1, **options)
        observed = self.module.run_matrix_test(values, **options)
        np.testing.assert_allclose(observed['t_obs'], wanted['t_obs'])
        np.testing.assert_array_equal(observed['cluster_p_values'], wanted['cluster_p_values'])
        self.assertEqual(observed['tail'], 1)
        self.assertNotIn('correction_factor', observed)

    def test_broken_trial_partitions_are_rejected(self):
        values = fixture_values()
        records = [json.loads(text) for text in values['subject_provenance_json']]
        records[0]['test_indices'][0][0] = records[0]['train_indices'][0][0]
        values['subject_provenance_json'] = np.asarray([json.dumps(record) for record in records])
        path = save_fixture(self.root / 'input.npz', values)
        with self.assertRaisesRegex(ValueError, 'Overlapping'):
            self.module.load_group_result(path, 'discrete', 's1_to_s2')

    def test_three_discrete_inputs_are_sufficient_and_sources_are_preserved(self):
        source = self.root / 'inputs'
        hashes = {}
        for direction in DIRECTIONS:
            path = save_fixture(formal_path(source, 'discrete', direction), fixture_values(direction=direction))
            hashes[path] = digest(path)
        result = self.module.run_analysis(source, self.root / 'out', self.root / 'figures', n_permutations=32)
        self.assertEqual(result['status'], 'done')
        for direction, paths in result['directions'].items():
            self.assertTrue(Path(paths['figure_file']).read_bytes().startswith(b'\x89PNG'))
            with np.load(paths['result_file'], allow_pickle=False) as archive:
                self.assertEqual(str(archive['category']), 'discrete')
                self.assertEqual(int(archive['tail']), 1)
                self.assertFalse(any('nondiscrete' in key or 'difference' in key for key in archive.files))
        self.assertEqual(hashes, {path: digest(path) for path in hashes})

    def test_failure_invalidates_previous_images_and_marks_error(self):
        source = self.root / 'inputs'
        for direction in DIRECTIONS:
            save_fixture(formal_path(source, 'discrete', direction), fixture_values(direction=direction))
        result = self.module.run_analysis(source, self.root / 'out', self.root / 'figures', n_permutations=8)
        formal_path(source, 'discrete', DIRECTIONS[-1]).unlink()
        with self.assertRaises(FileNotFoundError):
            self.module.run_analysis(source, self.root / 'out', self.root / 'figures', n_permutations=8, overwrite=True)
        self.assertFalse(list((self.root / 'figures').glob('*.png')))
        with np.load(result['manifest_file'], allow_pickle=False) as archive:
            self.assertEqual(str(archive['status']), 'error')

    def test_output_aliasing_input_is_rejected_before_mutation(self):
        source = save_fixture(self.root / 'original.npz')
        before = digest(source)
        with self.assertRaises(ValueError):
            self.module._output_guard([source], [source], True)
        self.assertEqual(before, digest(source))


if __name__ == '__main__':
    unittest.main()


