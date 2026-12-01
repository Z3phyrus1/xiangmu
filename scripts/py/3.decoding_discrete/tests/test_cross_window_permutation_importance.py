"""Cross-lock permutation importance uses S1 models and held-out S2 mean EEG."""
import copy
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CATEGORY = ROOT.name.split('3.decoding_', 1)[1]
SCRIPT = ROOT / '37.0.plot_channel_pattern_and_importance.py'


def load_module():
    spec = importlib.util.spec_from_file_location('cross_window_importance_tested_' + CATEGORY, SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dataset():
    rng = np.random.RandomState(83)
    y = np.tile([0, 1], 30)
    s1_times = np.arange(-5, 16, dtype=float) / 100.
    s2_times = np.arange(15, 31, dtype=float) / 100.
    scales = np.asarray([.3, 2., 7.])[None, :, None]
    X_s1 = rng.normal(size=(60, 3, 21)) * scales + np.asarray([5., -3., 11.])[None, :, None]
    X_s2 = rng.normal(size=(60, 3, 16)) * scales + np.asarray([9., -6., 15.])[None, :, None]
    sign = (2 * y - 1)[:, None]
    X_s1[:, 0, :] += sign * .6
    # Reverse the target-lock association so real permutation importance must
    # retain negative values when shuffling improves this transferred model.
    X_s2[:, 0, :] -= sign * .6
    # The requested half-open windows exclude these extreme endpoint values.
    X_s1[:, :, -1] = 10000.
    X_s2[:, :, -1] = 20000.
    return dict(X_s1=X_s1, X_s2=X_s2, y=y, s1_times=s1_times, s2_times=s2_times,
                trial_keys=np.asarray(['subsynthetic:1:%d' % i for i in range(60)]),
                ch_names=np.asarray(['F3', 'Cz', 'P4']))


class CrossWindowPermutationImportanceTests(unittest.TestCase):
    def setUp(self):
        if not SCRIPT.exists():
            self.fail('The corrected S1-to-S2 window permutation-importance entry has not been implemented')
        self.module = load_module()
        if not hasattr(self.module, 'compute_window_importance'):
            self.fail('37.0 still implements the superseded same-lock map reader instead of the corrected analysis')
        self.inputs = dataset()
        self.settings = dict(n_splits=2, test_size=.25, random_state=19, n_repeats=3,
                             n_jobs=1, c_value=1., max_iter=3000)

    def compute(self, inputs=None, **changes):
        settings = dict(self.settings)
        settings.update(changes)
        return self.module.compute_window_importance(**(self.inputs if inputs is None else inputs), **settings)

    def group_records(self):
        first = self.compute()
        first.update(subject='sub1', category=CATEGORY)
        # Keep metadata from a real computation, but use a hand-controlled valid
        # score/importance fixture so the group SEM has an independent answer.
        base = np.arange(45, dtype=float).reshape(3, 15) * .001 - .02
        raw = (base[None, :, :, None]
               + np.asarray([-.05, .05])[:, None, None, None]
               + np.asarray([-.01, 0., .01])[None, None, None, :])
        first['importance_repeats'] = raw
        first['importances_mean'] = raw.mean(axis=-1)
        first['importances_std'] = raw.std(axis=-1)
        first['subject_importance'] = base.copy()
        first['baseline_auc'] = np.full((2, 15), .55)
        first['subject_baseline_auc'] = np.full(15, .55)
        second = copy.deepcopy(first)
        second['subject'] = 'sub2'
        for key in ('importance_repeats', 'importances_mean', 'subject_importance'):
            second[key] = np.asarray(second[key]) + .02
        for key in ('baseline_auc', 'subject_baseline_auc'):
            second[key] = np.asarray(second[key]) + .04
        return [first, second]

    def test_fifteen_source_models_and_ten_target_samples_mean_eeg_before_scoring(self):
        result = self.compute()
        np.testing.assert_allclose(result['source_times'], np.arange(15) / 100., atol=1e-12)
        np.testing.assert_allclose(result['target_times'], np.arange(20, 30) / 100., atol=1e-12)
        expected = self.inputs['X_s2'][:, :, 5:15].mean(axis=2)
        np.testing.assert_allclose(result['target_window_mean'], expected)
        self.assertEqual(result['baseline_auc'].shape, (2, 15))
        self.assertEqual(result['importance_repeats'].shape, (2, 3, 15, 3))
        self.assertEqual(result['subject_importance'].shape, (3, 15))
        np.testing.assert_array_equal(result['labels'], self.inputs['y'])
        np.testing.assert_array_equal(result['classes'], [0, 1])
        np.testing.assert_array_equal(result['trial_keys'], self.inputs['trial_keys'])
        np.testing.assert_array_equal(result['ch_names'], self.inputs['ch_names'])
        self.assertEqual(result['fit_convergence_warning_counts'].shape, (2, 15))

    def test_actual_sklearn_api_receives_each_source_fitted_pipeline_and_only_target_holdout(self):
        from sklearn.inspection import permutation_importance as real_importance
        from sklearn.preprocessing import StandardScaler
        captured = []
        def checked_call(estimator, X, y, **kwargs):
            captured.append(dict(estimator=estimator, X=np.asarray(X).copy(), y=np.asarray(y).copy(),
                                 source_mean=estimator.steps[0][1].mean_.copy(), options=dict(kwargs)))
            return real_importance(estimator, X, y, **kwargs)
        # Patch before import: supports both normal module imports and lazy API imports.
        with patch('sklearn.inspection.permutation_importance', side_effect=checked_call):
            self.module = load_module()
            result = self.compute()
        self.assertEqual(len(captured), 2 * 15)
        target = self.inputs['X_s2'][:, :, 5:15].mean(axis=2)
        for fold in range(2):
            train, test = result['train_indices'][fold], result['test_indices'][fold]
            self.assertEqual(len(np.intersect1d(train, test)), 0)
            self.assertEqual(len(train) + len(test), 60)
            for source_index in range(15):
                source_mean = self.inputs['X_s1'][train, :, source_index + 5].mean(axis=0)
                matches = [call for call in captured
                           if np.array_equal(call['X'], target[test])
                           and np.allclose(call['source_mean'], source_mean, rtol=0., atol=1e-12)]
                self.assertEqual(len(matches), 1)
                call = matches[0]
                self.assertIsInstance(call['estimator'].steps[0][1], StandardScaler)
                np.testing.assert_allclose(call['source_mean'], source_mean)
                np.testing.assert_allclose(call['X'], target[test])
                np.testing.assert_array_equal(call['y'], self.inputs['y'][test])
                self.assertEqual(call['options']['scoring'], 'roc_auc')
                self.assertEqual(call['options']['n_repeats'], 3)
                self.assertEqual(int(call['options']['random_state']), int(result['permutation_seeds'][fold]))
                classifier = call['estimator'].steps[-1][1]
                self.assertEqual(classifier.penalty, 'l1')
                self.assertEqual(classifier.class_weight, 'balanced')
                self.assertEqual(classifier.solver, 'liblinear')
                self.assertEqual(classifier.C, 1.)
                self.assertEqual(classifier.max_iter, 3000)

    def test_scores_repeats_and_population_std_match_independent_fitted_pipeline_reference(self):
        from sklearn.inspection import permutation_importance
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import get_scorer
        from sklearn.model_selection import StratifiedShuffleSplit
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        result = self.compute()
        X_target = self.inputs['X_s2'][:, :, 5:15].mean(axis=2)
        independent_splits = list(StratifiedShuffleSplit(n_splits=2, test_size=.25, random_state=19).split(
            self.inputs['X_s1'], self.inputs['y']))
        expected_raw = np.empty((2, 3, 15, 3))
        expected_baseline = np.empty((2, 15))
        for fold, (train, test) in enumerate(independent_splits):
            np.testing.assert_array_equal(result['train_indices'][fold], train)
            np.testing.assert_array_equal(result['test_indices'][fold], test)
            for source_index in range(15):
                model = make_pipeline(StandardScaler(), LogisticRegression(
                    solver='liblinear', penalty='l1', class_weight='balanced',
                    C=1., max_iter=3000, random_state=19))
                model.fit(self.inputs['X_s1'][train, :, source_index + 5], self.inputs['y'][train])
                expected_baseline[fold, source_index] = get_scorer('roc_auc')(
                    model, X_target[test], self.inputs['y'][test])
                importance = permutation_importance(model, X_target[test], self.inputs['y'][test],
                    scoring='roc_auc', n_repeats=3, n_jobs=1,
                    random_state=int(result['permutation_seeds'][fold]))
                expected_raw[fold, :, source_index] = importance.importances
        np.testing.assert_allclose(result['baseline_auc'], expected_baseline, atol=1e-13)
        np.testing.assert_allclose(result['importance_repeats'], expected_raw, atol=1e-13)
        np.testing.assert_allclose(result['importances_mean'], expected_raw.mean(axis=-1), atol=1e-13)
        np.testing.assert_allclose(result['importances_std'], expected_raw.std(axis=-1), atol=1e-13)
        np.testing.assert_allclose(result['subject_importance'], expected_raw.mean(axis=(0, 3)), atol=1e-13)
        np.testing.assert_allclose(result['subject_baseline_auc'], expected_baseline.mean(axis=0), atol=1e-13)

    def test_negative_feature_importance_is_not_clipped_to_zero(self):
        result = self.compute()
        # Source-predictive information reverses at the target lock in this fixture.
        self.assertTrue(np.any(result['importance_repeats'] < 0.))
        np.testing.assert_allclose(result['importances_mean'], result['importance_repeats'].mean(axis=-1))
        self.assertTrue(np.any(result['importances_mean'] < 0.))

    def test_missing_source_or_target_sample_is_rejected_and_tiny_boundary_noise_is_tolerated(self):
        for time_key, data_key, index in [('s1_times', 'X_s1', 10), ('s2_times', 'X_s2', 10)]:
            values = copy.deepcopy(self.inputs)
            values[time_key] = np.delete(values[time_key], index)
            values[data_key] = np.delete(values[data_key], index, axis=2)
            with self.subTest(time_key=time_key), self.assertRaises((ValueError, RuntimeError)):
                self.compute(values)
        values = copy.deepcopy(self.inputs)
        values['s1_times'] += np.resize([1e-13, -1e-13], len(values['s1_times']))
        values['s2_times'] += np.resize([-1e-13, 1e-13], len(values['s2_times']))
        result = self.compute(values)
        self.assertEqual(len(result['source_times']), 15)
        self.assertEqual(len(result['target_times']), 10)
        np.testing.assert_allclose(result['target_window_mean'], self.inputs['X_s2'][:, :, 5:15].mean(axis=2))

    def test_invalid_labels_trial_keys_channels_and_nonfinite_input_are_rejected(self):
        cases = []
        values = copy.deepcopy(self.inputs); values['y'] = np.linspace(0., 1., 60); cases.append(values)
        values = copy.deepcopy(self.inputs); values['y'] = np.zeros(60, dtype=int); cases.append(values)
        values = copy.deepcopy(self.inputs); values['trial_keys'] = np.asarray(['duplicate'] * 60); cases.append(values)
        values = copy.deepcopy(self.inputs); values['ch_names'] = np.asarray(['F3', 'F3', 'P4']); cases.append(values)
        values = copy.deepcopy(self.inputs); values['X_s1'][0, 0, 0] = np.nan; cases.append(values)
        values = copy.deepcopy(self.inputs); values['X_s2'] = values['X_s2'][:, :2]; cases.append(values)
        values = copy.deepcopy(self.inputs); values['X_s2'] = values['X_s2'][:-1]; cases.append(values)
        values = copy.deepcopy(self.inputs); values['s1_times'][5] = values['s1_times'][6]; cases.append(values)
        for index, values in enumerate(cases):
            with self.subTest(case=index), self.assertRaises((ValueError, RuntimeError)):
                self.compute(values)

    def test_repeated_execution_is_reproducible_including_shared_fold_permutation_seeds(self):
        first, second = self.compute(), self.compute()
        for key in ['baseline_auc', 'importance_repeats', 'train_indices', 'test_indices', 'permutation_seeds']:
            np.testing.assert_array_equal(first[key], second[key])

    def test_group_mean_and_sem_use_independent_subjects_after_all_within_subject_averages(self):
        records = self.group_records()
        group = self.module.summarize_subjects(records, expected_subjects=['sub1', 'sub2'])
        np.testing.assert_array_equal(group['subjects'], ['sub1', 'sub2'])
        self.assertEqual(group['subject_importances'].shape, (2, 3, 15))
        np.testing.assert_allclose(group['subject_importances'][0], records[0]['subject_importance'])
        np.testing.assert_allclose(group['mean_importance'], records[0]['subject_importance'] + .01)
        np.testing.assert_allclose(group['sem_importance'], np.full((3, 15), .01), atol=1e-13)
        np.testing.assert_allclose(group['baseline_auc_mean'], records[0]['subject_baseline_auc'] + .02)
        np.testing.assert_allclose(group['baseline_auc_sem'], np.full(15, .02), atol=1e-13)
        self.assertEqual(group['subject_baseline_auc'].shape, (2, 15))
        np.testing.assert_array_equal(group['source_times'], records[0]['source_times'])
        np.testing.assert_array_equal(group['target_times'], records[0]['target_times'])

    def test_group_cohort_order_is_explicit_and_missing_or_duplicate_subjects_reject(self):
        records = self.group_records()
        group = self.module.summarize_subjects(records, expected_subjects=['sub2', 'sub1'])
        np.testing.assert_array_equal(group['subjects'], ['sub2', 'sub1'])
        np.testing.assert_allclose(group['subject_importances'][0], records[1]['subject_importance'])
        with self.assertRaises((ValueError, RuntimeError)):
            self.module.summarize_subjects(records, expected_subjects=['sub1', 'sub3'])
        with self.assertRaises((ValueError, RuntimeError)):
            self.module.summarize_subjects(records + [copy.deepcopy(records[0])])

    def write_records(self, records, root):
        root = Path(root)
        for record in records:
            path = self.module.subject_path(root, record['subject'])
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **record)

    def test_group_requested_settings_cannot_silently_read_different_cv(self):
        import tempfile
        records = self.group_records()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_records(records, root / 'subjects')
            try:
                result = self.module.run_group(['sub1', 'sub2'], root / 'subjects',
                    root / 'group', root / 'figures',
                    expected_settings=dict(self.settings, n_splits=99))
            except TypeError:
                self.fail('Group execution does not yet validate explicitly requested settings')
            except RuntimeError as error:
                self.assertIn('n_splits', str(error))
            else:
                self.fail('Group silently accepted incompatible requested settings: %r' % result)

    def test_group_rejects_unproved_skip_without_full_analysis_parameters(self):
        import tempfile
        records = self.group_records()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_records(records, root / 'subjects')
            self.write_records([dict(schema=self.module.SCHEMA, status='skipped', category=CATEGORY,
                subject='sub3', skip_kind='insufficient_binary_classes_or_trials',
                reason='Too few target trials with test_size=.01')], root / 'subjects')
            with self.assertRaisesRegex(RuntimeError, 'sub3'):
                self.module.run_group(['sub1', 'sub2', 'sub3'], root / 'subjects',
                    root / 'group', root / 'figures')

    def test_both_subjects_cannot_share_wrong_fixed_window_metadata(self):
        records = self.group_records()
        for record in records:
            record['source_window'] = np.asarray([9., 10.])
        with self.assertRaises(ValueError):
            self.module.summarize_subjects(records)

    def test_failed_subject_replacement_invalidates_only_related_corrected_group(self):
        import tempfile
        import json
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result_root, group_dir, figure_dir = root / 'subjects', root / 'group', root / 'figures'
            group_dir.mkdir(); figure_dir.mkdir()
            stem = 'group_' + self.module.CONDITION + '_' + CATEGORY
            archive = group_dir / (stem + '.npz')
            png = figure_dir / (stem + '.png')
            table = group_dir / (stem + '.csv')
            preserved = np.arange(45).reshape(3, 15)
            np.savez_compressed(archive, schema=self.module.GROUP_SCHEMA, status='done',
                category=CATEGORY, requested_subjects=np.asarray(['sub1', 'sub2']),
                subject_sources_json=json.dumps([
                    dict(subject=s, file=str(self.module.subject_path(result_root, s).resolve()),
                         sha256='a' * 64) for s in ['sub1', 'sub2']]),
                mean_importance=preserved)
            png.write_bytes(b'old completed figure'); table.write_text('old completed table')
            with patch.object(self.module, 'load_subject_data', side_effect=FileNotFoundError('missing test EEG')):
                try:
                    self.module.run_subject('sub1', result_root, overwrite=True,
                        group_result_dir=group_dir, figure_dir=figure_dir, **self.settings)
                except FileNotFoundError:
                    pass
                except TypeError:
                    self.fail('Subject stage cannot invalidate its custom corrected group')
            with np.load(archive, allow_pickle=False) as group:
                self.assertNotEqual(str(group['status']), 'done')
                np.testing.assert_array_equal(group['mean_importance'], preserved)
            self.assertFalse(png.exists())
            self.assertFalse(table.exists())

    def test_group_rejects_superseded_schema_or_incompatible_model_cv_target_axes(self):
        records = self.group_records()
        changes = [('schema', 'channel-sensor-time-maps-v1'), ('status', 'error'),
                   ('random_state', 999), ('c_value', 2.), ('n_repeats', 7),
                   ('n_splits', 3), ('scoring', 'accuracy'), ('label_definition', 'abs2 < sub2.w1'),
                   ('source_times', np.arange(15) / 100. + .001),
                   ('target_times', np.arange(20, 30) / 100. + .001),
                   ('ch_names', records[1]['ch_names'][::-1]),
                   ('classes', np.asarray([1, 0]))]
        for field, value in changes:
            changed = copy.deepcopy(records)
            changed[1][field] = value
            with self.subTest(field=field), self.assertRaises((ValueError, RuntimeError)):
                self.module.summarize_subjects(changed)


if __name__ == '__main__':
    unittest.main()

