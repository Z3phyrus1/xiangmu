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


class W1CategoryMatrixComparisonTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('w1_category_matrix_' + CATEGORY, SCRIPT)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.assertTrue(hasattr(self.module, 'run_matrix_test'),
                        '36.0 lacks the corrected independent-group full-matrix API run_matrix_test')
        self.assertTrue(hasattr(self.module, 'validate_group_pair'),
                        '36.0 lacks full independent-group provenance/axis validation')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def pair(self, direction='s1_to_s2'):
        groups = []
        for category, n in [('discrete', 8), ('nondiscrete', 6)]:
            path = save_fixture(self.root / (category + '.npz'), fixture_values(category, direction, n))
            groups.append(self.module.load_group_result(path, category, direction))
        return groups

    def matrices(self):
        return [fixture_values(cat, n_subjects=n)['subject_means']
                for cat, n in [('discrete', 8), ('nondiscrete', 6)]]

    def infer(self, *matrices, **settings):
        options = dict(n_permutations=32, random_state=19, n_jobs=1)
        options.update(settings)
        if not matrices:
            matrices = self.matrices()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return self.module.run_matrix_test(*matrices, **options)

    def test_real_mne_call_gets_two_original_subject_auc_groups_and_rectangular_adjacency(self):
        from mne.stats import permutation_cluster_test
        from scipy.stats import t, ttest_ind
        matrices = self.matrices()
        with patch('mne.stats.permutation_cluster_test', wraps=permutation_cluster_test) as actual:
            result = self.infer(*matrices)
        self.assertEqual(actual.call_count, 1)
        args, kwargs = actual.call_args
        supplied = args[0] if args else kwargs['X']
        self.assertEqual(len(supplied), 2)
        for observed, expected in zip(supplied, matrices):
            np.testing.assert_array_equal(observed, expected)
        self.assertEqual(kwargs['tail'], 0)
        self.assertEqual(kwargs['n_permutations'], 32)
        self.assertEqual(kwargs['n_jobs'], 1)
        self.assertEqual(kwargs.get('seed', kwargs.get('rng')), 19)
        self.assertTrue(callable(kwargs['stat_fun']))
        self.assertAlmostEqual(float(kwargs['threshold']), t.ppf(.975, 8 + 6 - 2))
        adjacency = kwargs['adjacency'].tocsr()
        self.assertEqual(adjacency.shape, (35, 35))
        self.assertEqual(adjacency[0, 1], 1)
        self.assertEqual(adjacency[0, 7], 1)
        self.assertEqual(adjacency[6, 7], 0, 'flattened row-end must not join next row-start')
        self.assertEqual(adjacency[0, 8], 0, 'diagonals must not be adjacent')
        expected_t = ttest_ind(*matrices, axis=0, equal_var=True).statistic
        np.testing.assert_allclose(result['t_obs'], expected_t, atol=1e-12, rtol=1e-12)
        self.assertEqual(result['t_obs'].shape, (5, 7))

    def test_signed_clusters_and_three_direction_family_correction(self):
        result = self.infer(n_permutations=64)
        masks = np.asarray(result['cluster_masks'])
        self.assertEqual(masks.shape[1:], (5, 7))
        self.assertTrue(masks.dtype == np.dtype(bool))
        self.assertTrue(np.any(result['t_obs'] > 0.))
        self.assertTrue(np.any(result['t_obs'] < 0.))
        signs = []
        for mask in masks:
            self.assertTrue(mask.any())
            values = result['t_obs'][mask]
            self.assertTrue(np.all(values > 0.) or np.all(values < 0.))
            signs.append(np.sign(values[0]))
        self.assertIn(1., signs)
        self.assertIn(-1., signs)
        raw = np.asarray(result['cluster_p_values'])
        adjusted = np.asarray(result['cluster_p_values_corrected'])
        np.testing.assert_array_equal(adjusted, np.minimum(1., 3. * raw))
        expected = np.any(masks[adjusted < .05], axis=0) if len(masks) else np.zeros((5, 7), bool)
        np.testing.assert_array_equal(result['significant_mask'], expected)

    def test_seed_reproducibility_and_subject_group_order_reverses_signed_statistic(self):
        left, right = self.matrices()
        first, second = self.infer(left, right), self.infer(left, right)
        for key in ('t_obs', 'cluster_masks', 'cluster_p_values', 'h0'):
            np.testing.assert_array_equal(first[key], second[key])
        reversed_groups = self.infer(right, left)
        np.testing.assert_allclose(reversed_groups['t_obs'], -first['t_obs'], atol=1e-12, rtol=1e-12)

    def test_equal_constant_cells_are_zero_and_other_undefined_statistics_are_rejected(self):
        left, right = self.matrices()
        left[:, 2, 2], right[:, 2, 2] = .5, .5
        result = self.infer(left, right)
        self.assertEqual(float(result['t_obs'][2, 2]), 0.)
        left[:, 2, 2], right[:, 2, 2] = .6, .5
        with self.assertRaises((ValueError, RuntimeError)):
            self.infer(left, right)
        result = self.infer(np.full((4, 3, 5), .5), np.full((5, 3, 5), .5))
        self.assertEqual(np.asarray(result['cluster_masks']).shape, (0, 3, 5))
        self.assertFalse(np.asarray(result['significant_mask']).any())
        np.testing.assert_array_equal(result['t_obs'], np.zeros((3, 5)))

    def test_invalid_raw_shapes_nonfinite_auc_and_options_are_rejected(self):
        left, right = self.matrices()
        for bad_left, bad_right in [(left[:2], right), (left, right[:, :, :-1]),
                                     (left[0], right), (left, np.zeros((6, 5, 0)))]:
            with self.subTest(shape=np.shape(bad_left)), self.assertRaises((ValueError, RuntimeError)):
                self.infer(bad_left, bad_right)
        for bad in (np.nan, np.inf, -.1, 1.1):
            changed = left.copy()
            changed[0, 0, 0] = bad
            with self.subTest(bad=bad), self.assertRaises((ValueError, RuntimeError)):
                self.infer(changed, right)
        for options in [dict(n_permutations=1), dict(n_permutations=True), dict(n_jobs=0),
                        dict(alpha=0.), dict(alpha=1.), dict(cluster_forming_p=1.),
                        dict(random_state=-1), dict(random_state=2 ** 32)]:
            with self.subTest(options=options), self.assertRaises((ValueError, RuntimeError)):
                self.infer(**options)

    def test_loader_preserves_each_full_direction_cohort_axes_auc_and_provenance(self):
        for direction in DIRECTIONS:
            for category, n in [('discrete', 8), ('nondiscrete', 6)]:
                values = fixture_values(category, direction, n)
                path = save_fixture(self.root / (category + '.npz'), values)
                result = self.module.load_group_result(path, category, direction)
                np.testing.assert_array_equal(result['subject_means'], values['subject_means'])
                np.testing.assert_array_equal(result['train_times'], values['train_times'])
                np.testing.assert_array_equal(result['test_times'], values['test_times'])
                np.testing.assert_array_equal(result['subjects'], values['subjects'])
                self.assertEqual(result['source_sha256'], digest(path))
                self.assertEqual(len(result['provenance']), n)
                self.assertEqual(len(result['excluded']), 1)

    def test_independent_pair_allows_unequal_n_and_rejects_overlap_axes_and_configs(self):
        left, right = self.pair()
        self.module.validate_group_pair(left, right)
        changed = copy.deepcopy(right)
        changed['subjects'][0] = left['subjects'][0]
        with self.assertRaises((ValueError, RuntimeError)):
            self.module.validate_group_pair(left, changed)
        for key in ('train_times', 'test_times'):
            changed = copy.deepcopy(right)
            changed[key] = changed[key] + .01
            with self.subTest(key=key), self.assertRaises((ValueError, RuntimeError)):
                self.module.validate_group_pair(left, changed)
        for key, value in [('n_splits', 99), ('test_size', .3), ('random_state', 17),
                           ('ch_names', ['C4', 'C3']), ('label_definition', 'wrong'),
                           ('model_json', json.dumps(dict(C=999)))]:
            changed = copy.deepcopy(right)
            changed['metadata'][key] = value
            with self.subTest(key=key), self.assertRaises((ValueError, RuntimeError)):
                self.module.validate_group_pair(left, changed)

    def test_loader_rejects_stale_schema_wrong_direction_status_and_auc(self):
        base = fixture_values()
        for changes in [dict(schema='fixed-source-s1-w1-s2-window-cluster-v1'),
            dict(status='pending'), dict(status='error'), dict(category='nondiscrete'),
            dict(condition='s1_to_r1_w1_all_all'), dict(target='acc1'),
            dict(scoring='r2'), dict(subjects=np.asarray(['sub1'] * 8))]:
            values = copy.deepcopy(base)
            values.update(changes)
            path = save_fixture(self.root / 'bad.npz', values)
            with self.subTest(changes=list(changes)), self.assertRaises((ValueError, RuntimeError)):
                self.module.load_group_result(path, 'discrete', 's1_to_s2')
        for bad in (np.nan, -.01, 1.01):
            values = copy.deepcopy(base)
            values['subject_means'][0, 0, 0] = bad
            path = save_fixture(self.root / 'bad.npz', values)
            with self.subTest(bad=bad), self.assertRaises((ValueError, RuntimeError)):
                self.module.load_group_result(path, 'discrete', 's1_to_s2')

    def test_loader_rejects_broken_provenance_and_incomplete_time_grid(self):
        for change in ('missing_trial_key', 'overlapping_cv', 'identity', 'baseline', 'axis'):
            values = fixture_values()
            records = [json.loads(text) for text in values['subject_provenance_json']]
            if change == 'missing_trial_key':
                records[0].pop('trial_keys')
            elif change == 'overlapping_cv':
                records[0]['test_indices'][0] = [0, 9]
            elif change == 'identity':
                records[0]['subject'] = 'sub999'
            elif change == 'baseline':
                records[0]['test_input_metadata']['baseline_applied'] = False
            else:
                values['train_times'][2] += .01
            values['subject_provenance_json'] = np.asarray([json.dumps(x) for x in records])
            path = save_fixture(self.root / 'bad.npz', values)
            with self.subTest(change=change), self.assertRaises((ValueError, RuntimeError)):
                self.module.load_group_result(path, 'discrete', 's1_to_s2')


    def input_roots(self):
        roots = {cat: self.root / ('input_' + cat) for cat in ('discrete', 'nondiscrete')}
        paths = []
        for direction in DIRECTIONS:
            for cat, n in [('discrete', 8), ('nondiscrete', 6)]:
                path = formal_path(roots[cat], cat, direction)
                save_fixture(path, fixture_values(cat, direction, n))
                paths.append(path)
        return roots, paths

    def joint(self, roots, **settings):
        options = dict(n_permutations=16, random_state=19, n_jobs=1)
        options.update(settings)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return self.module.run_analysis(roots['discrete'], roots['nondiscrete'],
                self.root / 'output', self.root / 'figures', **options)

    def test_all_three_joint_artifacts_preserve_full_input_subjects_and_three_panel_figures(self):
        roots, paths = self.input_roots()
        before = {path: digest(path) for path in paths}
        result = self.joint(roots)
        self.assertEqual(set(result['directions']), set(DIRECTIONS))
        with np.load(result['manifest_file'], allow_pickle=False) as z:
            self.assertEqual(z['status'].item(), 'done')
        for direction in DIRECTIONS:
            artifact = result['directions'][direction]
            with np.load(artifact['result_file'], allow_pickle=False) as z:
                self.assertEqual(z['status'].item(), 'done')
                self.assertEqual(z['direction'].item(), direction)
                for cat, n in [('discrete', 8), ('nondiscrete', 6)]:
                    original = fixture_values(cat, direction, n)
                    np.testing.assert_array_equal(z[cat + '_subjects'], original['subjects'])
                    np.testing.assert_array_equal(z[cat + '_subject_means'], original['subject_means'])
                self.assertEqual(z['t_obs'].shape, (5, 7))
                np.testing.assert_array_equal(z['train_times'], original['train_times'])
                np.testing.assert_array_equal(z['test_times'], original['test_times'])
                np.testing.assert_array_equal(z['cluster_p_values_corrected'],
                                              np.minimum(1., 3. * z['cluster_p_values']))
                self.assertEqual(z['cluster_masks'].shape[1:], (5, 7))
            figure = Path(artifact['figure_file'])
            self.assertTrue(figure.is_file())
            self.assertTrue(figure.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'))
        self.assertEqual(before, {path: digest(path) for path in paths})
        owned = list((self.root / 'output').glob('*')) + list((self.root / 'figures').glob('*'))
        output_before = {path: digest(path) for path in owned if path.is_file()}
        with self.assertRaises((ValueError, FileExistsError, RuntimeError)):
            self.joint(roots)
        self.assertEqual(output_before, {path: digest(path) for path in output_before})

    def test_missing_sixth_input_invalidates_joint_success_and_all_old_presentation(self):
        roots, paths = self.input_roots()
        result = self.joint(roots)
        before = {path: digest(path) for path in paths[:-1]}
        paths[-1].unlink()
        with self.assertRaises((ValueError, FileNotFoundError, RuntimeError)):
            self.joint(roots, overwrite=True)
        with np.load(result['manifest_file'], allow_pickle=False) as z:
            self.assertEqual(z['status'].item(), 'error')
        self.assertEqual(list((self.root / 'figures').glob('*.png')), [])
        self.assertEqual(list((self.root / 'output').glob('*.csv')), [])
        self.assertEqual(before, {path: digest(path) for path in paths[:-1]})

    def test_mne_failure_and_interruption_are_not_presented_as_joint_success(self):
        roots, paths = self.input_roots()
        before = {path: digest(path) for path in paths}
        manifest = self.root / 'output' / 'w1_generalization_category_comparison.npz'
        for error in (RuntimeError('synthetic MNE failure'), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__):
                with patch('mne.stats.permutation_cluster_test', side_effect=error):
                    with self.assertRaises((RuntimeError, KeyboardInterrupt)):
                        self.joint(roots, overwrite=True)
                with np.load(manifest, allow_pickle=False) as z:
                    self.assertEqual(z['status'].item(), 'error')
                self.assertEqual(list((self.root / 'figures').glob('*.png')), [])
                self.assertEqual(list((self.root / 'output').glob('*.csv')), [])
        self.assertEqual(before, {path: digest(path) for path in paths})

    def test_resolved_output_alias_to_any_of_six_inputs_is_rejected_before_mutation(self):
        roots, paths = self.input_roots()
        before = {path: digest(path) for path in paths}
        output = self.root / 'output'
        output.mkdir()
        alias = output / 'r1_to_s2_w1_discrete_vs_nondiscrete_cluster.npz'
        try:
            os.symlink(str(paths[0].resolve()), str(alias))
        except (OSError, NotImplementedError):
            # Windows may deny symlinks without admin privileges. A same-volume
            # hardlink exercises the same input-alias protection without them.
            os.link(str(paths[0].resolve()), str(alias))
        with self.assertRaises((ValueError, RuntimeError)):
            self.joint(roots, overwrite=True)
        self.assertTrue(os.path.samefile(str(alias), str(paths[0])))
        self.assertEqual(before, {path: digest(path) for path in paths})
        self.assertFalse((output / 'w1_generalization_category_comparison.npz').exists())


if __name__ == '__main__':
    unittest.main()
