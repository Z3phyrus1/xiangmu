"""Rectangular cross-lock group tests keep direction, subjects and targets intact."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CATEGORY = ROOT.name.split('3.decoding_', 1)[1]


def spec(family='standard', subset='all', session_set='all', train='s1', test='r1', target='acc1', scoring='roc_auc'):
    return dict(family=family, condition='%s_to_%s_%s_%s_%s' % (train, test, target, subset, session_set),
                lock=train, train_lock=train, test_lock=test, target=target, subset=subset,
                session_set=session_set, scoring=scoring, chance_level=.5 if scoring == 'roc_auc' else 0.,
                label_definition='acc1 == 1' if scoring == 'roc_auc' else 'abs1 - w1',
                source='3.0' if scoring == 'roc_auc' else '15.0',
                model_kind='fixed_logreg' if scoring == 'roc_auc' else 'ridge')


def write(root, subject, specification=None, mean=None, **changes):
    specification = spec() if specification is None else specification
    mean = np.array([[.6, .7, .55], [.51, .65, .6]]) if mean is None else np.asarray(mean)
    raw = np.stack([mean - .01, mean + .01])
    values = dict(schema='functional-cross-lock-generalization-v1', status='done', reason='',
                  category=CATEGORY, subject=subject, **specification)
    values.update(n_splits=2, test_size=.25, random_state=17, n_jobs=1,
                  model_json=json.dumps({'estimator': 'logreg', 'C': 1.}),
                  cv_kind='StratifiedShuffleSplit' if specification['scoring'] == 'roc_auc' else 'ShuffleSplit',
                  scores_raw=raw, scores_mean=mean, scores_sem=raw.std(axis=0, ddof=1) / np.sqrt(2),
                  train_times=np.array([-.1, 0.]), test_times=np.array([-.1, 0., .1]),
                  labels=np.tile([0, 1], 4) if specification['scoring'] == 'roc_auc' else np.arange(8) / 3.,
                  classes=np.array([0, 1]) if specification['scoring'] == 'roc_auc' else np.array([]),
                  trial_keys=np.array(['%s:%s:%s:%d' % (subject, specification['subset'], specification['session_set'], k) for k in range(8)]),
                  trial_indices=np.arange(8), train_indices=np.array([[0, 1, 2, 3, 4, 5], [2, 3, 4, 5, 6, 7]]),
                  test_indices=np.array([[6, 7], [0, 1]]), n_trials=8, ch_names=np.array(['C3', 'C4']),
                  input_fingerprint='joined-' + subject, train_input_fingerprint='s1-' + subject,
                  test_input_fingerprint='r1-' + subject,
                  train_input_metadata_json='{}', test_input_metadata_json='{}')
    for side in ('train', 'test'):
        values.update({side + '_preprocessing_schema': 's1-common-mean-v2',
                       side + '_baseline': np.array([-1.2, 0.]), side + '_baseline_applied': True,
                       side + '_crop': np.array([-.1, .1]), side + '_resample_hz': 10.})
    if specification['subset'] in ('high', 'low'):
        values['subset_definition'] = 'abs1 >= sub2.w1' if specification['subset'] == 'high' else 'abs1 < sub2.w1'
    values.update(changes)
    folder = root / subject / specification['family']
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ('%s_%s_cross_generalization_%s.npz' % (subject, specification['condition'], CATEGORY))
    np.savez_compressed(path, **values)
    return path


class CrossGeneralizationGroupTests(unittest.TestCase):
    def setUp(self):
        module_path = ROOT / 'cross_generalization_group.py'
        if not module_path.exists():
            self.fail('The rectangular cross-lock group analysis has not been implemented')
        description = importlib.util.spec_from_file_location('tested_cross_group_' + CATEGORY, module_path)
        self.module = importlib.util.module_from_spec(description)
        description.loader.exec_module(self.module)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def collect(self, specification=None, subjects=None):
        return self.module.collect_condition(self.root, spec() if specification is None else specification, subjects)

    def test_rectangular_subject_matrices_and_missing_subject_audit(self):
        write(self.root, 'sub2')
        write(self.root, 'sub1')
        (self.root / 'sub3').mkdir()
        result = self.collect()
        self.assertEqual(result['subjects'], ['sub1', 'sub2'])
        self.assertEqual(result['matrices'].shape, (2, 2, 3))
        np.testing.assert_array_equal(result['times']['test_times'], [-.1, 0., .1])
        self.assertEqual(result['excluded'][0]['subject'], 'sub3')
        self.assertIn('fingerprint', json.dumps(result['provenance']))

    def test_w1_auc_keeps_explicit_legacy_and_new_fit_provenance(self):
        selected = dict(spec(target='w1'), label_definition='abs1 >= sub2.w1')
        write(self.root, 'sub1', selected, label_definition='abs1 < sub2.w1')
        write(self.root, 'sub2', selected)
        result = self.collect(selected)
        self.assertEqual(result['subjects'], ['sub1', 'sub2'])
        self.assertEqual([r['confidence_polarity'] for r in result['provenance']], ['legacy_low_lt', 'high_ge'])
        self.assertEqual(result['provenance'][0]['metadata']['label_definition'], 'abs1 < sub2.w1')

    def test_conditioned_reader_rejects_opposite_subset_direction(self):
        selected = spec('confidence_conditioned', 'high')
        write(self.root, 'sub1', selected, subset_definition='abs1 < sub2.w1')
        result = self.collect(selected)
        self.assertEqual(result['subjects'], [])
        self.assertIn('confidence subset', result['excluded'][0]['reason'])

    def test_same_lock_schema_wrong_direction_target_or_labels_are_excluded(self):
        cases = [dict(schema='same-lock-temporal-generalization-v1'), dict(test_lock='s2'),
                 dict(target='acc2'), dict(lock='r1'), dict(labels=np.ones(8)),
                 dict(classes=np.array([1, 0])), dict(test_times=np.array([0., 0., .1]))]
        for i, change in enumerate(cases):
            write(self.root, 'sub%d' % i, **change)
        result = self.collect()
        self.assertEqual(result['subjects'], [])
        self.assertEqual(len(result['excluded']), len(cases))

    def test_saved_scores_and_trial_partition_must_be_consistent(self):
        cases = [dict(scores_mean=np.full((2, 3), .55)),
                 dict(test_indices=np.array([[0, 7], [0, 1]])),
                 dict(trial_keys=np.array(['duplicate'] * 8)),
                 dict(train_input_fingerprint=''),
                 dict(train_times=np.array([-.4, 0.]))]
        for i, change in enumerate(cases):
            write(self.root, 'sub%d' % i, **change)
        self.assertEqual(self.collect()['subjects'], [])

    def test_both_sides_model_and_preprocessing_match_across_subjects(self):
        write(self.root, 'sub1')
        write(self.root, 'sub2', test_preprocessing_schema='other')
        write(self.root, 'sub3', model_json=json.dumps({'C': 5.}))
        write(self.root, 'sub4', train_baseline=np.array([-1., 0.]))
        result = self.collect()
        self.assertEqual(result['subjects'], ['sub1'])
        self.assertEqual(len(result['excluded']), 3)

    def test_duplicate_identity_and_duplicate_subject_selection_cannot_double_count(self):
        path = write(self.root, 'sub1')
        shutil.copyfile(path, path.with_name('duplicate.npz'))
        self.assertEqual(self.collect()['subjects'], [])
        with self.assertRaises(ValueError):
            self.collect(subjects=['sub1', 'sub1'])

    def test_negative_r2_is_valid_and_uses_zero_reference(self):
        regression = spec('confidence_distance', target='abs1_minus_w1', scoring='r2')
        write(self.root, 'sub1', regression, mean=np.full((2, 3), -.3))
        result = self.collect(regression)
        self.assertEqual(result['subjects'], ['sub1'])
        np.testing.assert_allclose(result['matrices'], -.3)
        self.assertEqual(result['metadata']['chance_level'], 0.)

    def test_all_legitimate_subject_skips_are_not_estimable_but_missing_inputs_still_fail(self):
        specification = spec('confidence_by_difficulty', subset='hard', target='w1')
        subjects = ['sub1', 'sub2', 'sub3']
        for subject in subjects:
            write(self.root, subject, specification, status='skipped', reason='Only one confidence class')
        options = dict(specs=[specification], subjects=subjects, n_permutations=8, paired=False)
        result = self.module.run_group(self.root, self.root/'outputs', self.root/'figures', **options)
        self.assertEqual(result['exit_code'], 0)
        self.assertEqual(result['summary'][0]['status'], 'not_estimable')
        path = self.root/'outputs'/'confidence_by_difficulty'/'cross_lock'/specification['condition']/(specification['condition']+'_group_cross_generalization_'+CATEGORY+'.npz')
        with np.load(path, allow_pickle=False) as archive:
            self.assertEqual(str(archive['status']), 'not_estimable')
            self.assertIn('skipped', str(archive['reason']).lower())
        options['subjects'] = subjects + ['sub4']
        missing = self.module.run_group(self.root, self.root/'outputs', self.root/'figures', **options)
        self.assertEqual(missing['exit_code'], 1)
        self.assertEqual(missing['summary'][0]['status'], 'no_valid_data')

    def test_paired_semantic_buckets_include_both_locks_and_target(self):
        high = spec('confidence_conditioned', 'high')
        low = spec('confidence_conditioned', 'low')
        other_low = spec('confidence_conditioned', 'low', test='s2')
        other_target = spec('confidence_conditioned', 'low', target='acc2')
        pairs = self.module.build_paired_contrasts([high, low, other_low, other_target])
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]['positive'], high)
        self.assertEqual(pairs[0]['negative'], low)
        self.assertIn('s1_to_r1', pairs[0]['condition'])

    def test_hard_minus_easy_confidence_contrast_is_not_estimable_and_is_not_created(self):
        specifications = [spec('confidence_by_difficulty', subset=subset, target=target)
                          for subset in ('all', 'easy', 'hard') for target in ('acc1', 'acc2', 'w1')]
        contrasts = self.module.build_paired_contrasts(specifications)
        self.assertEqual(len(contrasts), 2)
        self.assertEqual({row['positive']['target'] for row in contrasts}, {'acc1', 'acc2'})

    def test_paired_subject_intersection_and_direction_mismatch_rejection(self):
        high, low = spec('confidence_conditioned', 'high'), spec('confidence_conditioned', 'low')
        write(self.root, 'sub1', high, mean=np.full((2, 3), .7))
        write(self.root, 'sub2', high, mean=np.full((2, 3), .8))
        write(self.root, 'sub2', low, mean=np.full((2, 3), .6))
        left, right = self.collect(high), self.collect(low)
        result = self.module.collect_contrast(left, right, 's1_to_r1_acc1_high_minus_low_all')
        self.assertEqual(result['subjects'], ['sub2'])
        np.testing.assert_allclose(result['matrices'], .2)
        right['metadata']['test_lock'] = 's2'
        with self.assertRaises(ValueError):
            self.module.collect_contrast(left, right, 'invalid')

    def test_paired_high_low_cannot_also_change_the_session_selection(self):
        high = spec('confidence_conditioned', 'high')
        low = spec('confidence_conditioned', 'low', session_set='early')
        write(self.root, 'sub1', high)
        write(self.root, 'sub1', low)
        with self.assertRaisesRegex(ValueError, 'session|contrast'):
            self.module.collect_contrast(self.collect(high), self.collect(low), 'invalid')

    def test_paired_overlapping_trials_are_audited_per_subject_and_other_pairs_survive(self):
        high, low = spec('confidence_conditioned', 'high'), spec('confidence_conditioned', 'low')
        shared = np.array(['shared:%d' % k for k in range(8)])
        for subject in ('sub1', 'sub2'):
            extra = dict(trial_keys=shared) if subject == 'sub1' else {}
            write(self.root, subject, high, mean=np.full((2, 3), .7), **extra)
            write(self.root, subject, low, mean=np.full((2, 3), .6), **extra)
        paired = self.module.collect_contrast(self.collect(high), self.collect(low), 'difference')
        self.assertEqual(paired['subjects'], ['sub2'])
        self.assertTrue(any(row['subject'] == 'sub1' and row['status'] == 'error'
                            and 'overlap' in row['reason'] for row in paired['excluded']))

    def test_paired_early_late_eeg_sessions_are_disjoint_when_recorded(self):
        late = spec('session_compare', session_set='late')
        early = spec('session_compare', session_set='early')
        write(self.root, 'sub1', late, eeg_sessions=np.array(['sess2', 'sess3']))
        write(self.root, 'sub1', early, eeg_sessions=np.array(['sess1', 'sess2']))
        paired = self.module.collect_contrast(self.collect(late), self.collect(early), 'difference')
        self.assertEqual(paired['subjects'], [])
        self.assertIn('session', paired['excluded'][0]['reason'].lower())

    def test_paired_actual_confidence_threshold_must_match_within_each_subject(self):
        high, low = spec('confidence_conditioned', 'high'), spec('confidence_conditioned', 'low')
        for subject in ('sub1', 'sub2'):
            write(self.root, subject, high, input_metadata_json=json.dumps({'sub2_w1': 1.}))
            write(self.root, subject, low, input_metadata_json=json.dumps({'sub2_w1': 2. if subject == 'sub1' else 1.}))
        paired = self.module.collect_contrast(self.collect(high), self.collect(low), 'difference')
        self.assertEqual(paired['subjects'], ['sub2'])
        self.assertTrue(any(row['subject'] == 'sub1' and 'w1' in row['reason'] for row in paired['excluded']))

    def test_failed_rerun_replaces_success_and_removes_stale_condition_figure(self):
        specification = spec()
        subjects = ['sub0', 'sub1', 'sub2']
        for index, subject in enumerate(subjects):
            write(self.root, subject, mean=np.full((2, 3), .6 + index * .04))
        output, figures = self.root / 'outputs', self.root / 'figures'
        options = dict(specs=[specification], subjects=subjects, n_permutations=8, paired=False)
        self.module.run_group(self.root, output, figures, **options)
        picture = figures / 'standard' / 'cross_lock' / (specification['condition'] + '_' + CATEGORY + '.png')
        self.assertTrue(picture.exists())
        for subject in subjects:
            write(self.root, subject, mean=np.full((2, 3), .6))
        result = self.module.run_group(self.root, output, figures, **options)
        self.assertEqual(result['exit_code'], 1)
        self.assertEqual(result['summary'][0]['status'], 'error')
        self.assertFalse(picture.exists())

    def test_interrupted_group_fit_invalidates_old_success_before_permutation(self):
        specification = spec()
        subjects = ['sub0', 'sub1', 'sub2']
        for index, subject in enumerate(subjects):
            write(self.root, subject, mean=np.full((2, 3), .6 + index * .04))
        output, figures = self.root / 'outputs', self.root / 'figures'
        options = dict(specs=[specification], subjects=subjects, n_permutations=8, paired=False)
        self.module.run_group(self.root, output, figures, **options)
        folder = output / 'standard' / 'cross_lock' / specification['condition']
        archive = folder / (specification['condition'] + '_group_cross_generalization_' + CATEGORY + '.npz')
        picture = figures / 'standard' / 'cross_lock' / (specification['condition'] + '_' + CATEGORY + '.png')
        with patch.object(self.module, 'run_cluster_test', side_effect=KeyboardInterrupt()):
            with self.assertRaises(KeyboardInterrupt):
                self.module.run_group(self.root, output, figures, **options)
        with np.load(archive, allow_pickle=False) as saved:
            self.assertEqual(str(saved['status']), 'pending')
            self.assertNotIn('scores_mean', saved.files)
        self.assertFalse(picture.exists())
        self.assertFalse((folder / ('cells_' + CATEGORY + '.csv')).exists())

    def test_real_rectangular_statistics_and_explicit_train_test_axis_labels(self):
        rng = np.random.RandomState(31)
        matrices = .5 + rng.normal(0, .01, (8, 2, 3))
        matrices[:, 1, 1:] += .1
        result = self.module.run_cluster_test(matrices, .5, n_permutations=64, random_state=2)
        self.assertEqual(result['significant_mask'].shape, (2, 3))
        self.assertTrue(result['significant_mask'][1, 1:].all())
        figure = self.module.plot_matrix(matrices.mean(axis=0), [-.1, 0.], [-.1, 0., .1],
                                        result['significant_mask'], 'Title', train_lock='s1', test_lock='r1')
        self.addCleanup(self.module.plt.close, figure)
        self.assertIn('R1', figure.axes[0].get_xlabel())
        self.assertIn('S1', figure.axes[0].get_ylabel())

    def test_plot_colors_are_centered_on_auc_or_zero_reference_and_differences_are_labelled(self):
        for reference, scoring in ((.5, 'roc_auc'), (0., 'roc_auc'), (0., 'r2')):
            figure = self.module.plot_matrix(np.array([[reference-.02, reference+.08]]), [0.], [0., .1],
                                            np.zeros((1, 2), dtype=bool), 'Reference',
                                            scoring=scoring, chance_level=reference, train_lock='s1', test_lock='s2')
            self.addCleanup(self.module.plt.close, figure)
            norm = figure.axes[0].collections[0].norm
            self.assertAlmostEqual(float(norm(reference)), .5)
            self.assertAlmostEqual(reference - norm.vmin, norm.vmax - reference)
            if scoring == 'roc_auc' and reference == 0.:
                self.assertEqual(figure.axes[-1].get_ylabel(), 'AUC difference')

    def test_group_sem_uses_subjects_and_saved_artifacts_keep_rectangular_coordinates(self):
        for index, offset in enumerate([0., .04, .08]):
            write(self.root, 'sub%d' % index, mean=np.full((2, 3), .6 + offset))
        output, figures = self.root / 'outputs', self.root / 'figures'
        result = self.module.run_group(self.root, output, figures, specs=[spec()],
                                       subjects=['sub0', 'sub1', 'sub2'], n_permutations=8, paired=False)
        self.assertEqual(result['exit_code'], 0)
        folder = output / 'standard' / 'cross_lock' / spec()['condition']
        path = folder / (spec()['condition'] + '_group_cross_generalization_' + CATEGORY + '.npz')
        with np.load(path, allow_pickle=False) as archive:
            self.assertEqual(str(archive['schema']), 'functional-cross-lock-group-v1')
            self.assertEqual(archive['subject_means'].shape, (3, 2, 3))
            np.testing.assert_allclose(archive['scores_sem'], .04 / np.sqrt(3))
            self.assertEqual(archive['significant_mask'].shape, (2, 3))
            self.assertIn('subject_provenance_json', archive.files)
        self.assertTrue((folder / ('cluster_coordinates_' + CATEGORY + '.csv')).exists())


if __name__ == '__main__':
    unittest.main()
