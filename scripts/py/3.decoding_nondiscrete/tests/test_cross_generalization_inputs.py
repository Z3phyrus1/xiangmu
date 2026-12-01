"""Cross-lock condition identities and real-FIF trial intersection contracts."""
from collections import Counter
import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import mne
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import common_settings as CS
import temporal_inputs
import utils
import test_temporal_inputs as temporal_fixture


class CrossCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cross = importlib.import_module('cross_generalization_inputs')

    def spec(self, family='standard', train='s1', test='r1', target='acc1',
             subset='all', stage='all'):
        return next(row for row in self.cross.condition_catalog([family])
                    if (row['train_lock'], row['test_lock'], row['target'],
                        row['subset'], row['session_set']) == (train, test, target, subset, stage))

    def test_default_nine_are_forward_cross_lock_with_same_targets(self):
        rows = self.cross.condition_catalog()
        self.assertEqual(len(rows), 9)
        self.assertEqual({row['family'] for row in rows}, {'standard'})
        self.assertEqual({(row['train_lock'], row['test_lock']) for row in rows}, set(self.cross.PAIRS))
        self.assertEqual({row['target'] for row in rows}, {'acc1', 'acc2', 'w1'})
        for row in rows:
            self.assertNotEqual(row['train_lock'], row['test_lock'])
            self.assertEqual(row['lock'], row['train_lock'])
            self.assertEqual(row['condition'],
                             '{train_lock}_to_{test_lock}_{target}_{subset}_{session_set}'.format(**row))

    def test_independent_families_and_explicit_filters(self):
        rows = self.cross.condition_catalog(['standard', 'session_compare', 'gateabs2',
                                             'confidence_by_difficulty'])
        self.assertEqual(Counter(row['family'] for row in rows),
                         {'standard': 9, 'session_compare': 18, 'gateabs2': 9,
                          'confidence_by_difficulty': 27})
        chosen = self.cross.condition_catalog(['standard'], train_locks=['s1'],
                                             test_locks=['r1'], targets=['acc1'])
        self.assertEqual(chosen, [self.spec()])
        for kwargs in ({'families': ['standard', 'standard']}, {'families': ['unknown']},
                       {'train_locks': ['r1'], 'test_locks': ['s1']}, {'targets': ['confidence2']},
                       {'targets': ['acc1', 'acc1']}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.cross.condition_catalog(**kwargs)

    def test_approved_scientific_exceptions_make_87_conditions(self):
        rows = self.cross.condition_catalog(self.cross.FAMILIES)
        self.assertEqual(len(rows), 87)
        self.assertEqual(Counter(row['family'] for row in rows),
                         {'standard': 9, 'session_compare': 18, 'confidence_conditioned': 12,
                          'confidence_distance': 12, 'gateabs2': 9, 'confidence_by_difficulty': 27})
        for row in rows:
            self.assertIn((row['train_lock'], row['test_lock']), self.cross.PAIRS)
            if row['family'] == 'confidence_distance':
                self.assertEqual((row['model_kind'], row['scoring'], row['chance_level']),
                                 ('ridge', 'r2', 0.))
            elif row['family'] == 'confidence_conditioned':
                self.assertIn(row['target'], ('acc1', 'acc2'))
                self.assertIn(row['subset'], ('low', 'high'))
        ridge = self.cross.make_estimator(self.spec('confidence_distance', target='abs1_minus_w1'),
                                          np.arange(20.), 7, .2)[-1]
        self.assertEqual(ridge.alpha, 1.)

    def test_source_models_keep_their_regularization(self):
        y = np.tile([0, 1], 12)
        for family in ('standard', 'confidence_by_difficulty'):
            estimator = self.cross.make_estimator(self.spec(family), y, 17, .25)[-1]
            self.assertEqual((estimator.penalty, estimator.class_weight, estimator.solver),
                             ('l1', 'balanced', 'liblinear'))
            self.assertEqual(estimator.random_state, 17)
        session = self.cross.make_estimator(self.spec('session_compare', stage='early'), y, 19, .2)[-1]
        self.assertEqual((session.penalty, session.class_weight, session.max_iter), ('l2', None, 1000))
        gate = self.cross.make_estimator(self.spec('gateabs2', subset='abs2_gt1'), y, 21, .25)[-1]
        self.assertEqual((gate.penalty, gate.class_weight, gate.cv), ('l1', 'balanced', 5))


class CrossReaderTests(CrossCatalogTests):
    def setUp(self):
        # Reuse the established four-session v2 FIF fixture without collecting
        # or rerunning its existing temporal test methods.
        self.inputs = temporal_inputs
        temporal_fixture.TemporalReaderTests.setUp(self)

    def load_cross(self, **selection):
        family = selection.pop('family', 'standard')
        return self.cross.load_condition('sub79', self.spec(family, **selection))

    def epoch_path(self, lock, session=1):
        token = {'s1': 'task1', 'r1': 'response1', 's2': 'task2'}[lock]
        return self.eeg_root / 'sub79' / ('clean_epochs_%s_ICA_sub79_rec_sess%d-epo.fif' % (token, session))

    def rewrite(self, lock, transform, session=1):
        path = self.epoch_path(lock, session)
        epochs = mne.read_epochs(path, preload=True, verbose=False)
        epochs = transform(epochs)
        epochs.save(path, overwrite=True, verbose=False)

    def test_same_acc1_labels_and_distinct_source_time_axes(self):
        data = self.load_cross(test='s2')
        np.testing.assert_array_equal(data['labels'], self.behavior.acc1)
        np.testing.assert_array_equal(data['trial_indices'], np.arange(64))
        self.assertEqual(len(data['train_epochs']), len(data['test_epochs']))
        self.assertLess(data['train_epochs'].times[0], data['test_epochs'].times[0])
        for side in ('train', 'test'):
            self.assertTrue(data[side + '_epochs'].metadata.s1b_applied.all())
            self.assertEqual(data[side + '_metadata']['resample_hz'], 100.)
        self.assertEqual(data['label_definition'], 'acc1')

    def test_join_dropped_epochs_by_keys_never_truncates_to_lengths(self):
        self.rewrite('s1', lambda ep: ep[np.setdiff1d(np.arange(len(ep)), [1, 3])])
        self.rewrite('r1', lambda ep: ep[np.setdiff1d(np.arange(len(ep)), [2, 3])])
        data = self.load_cross()
        expected = np.setdiff1d(np.arange(64), [1, 2, 3])
        np.testing.assert_array_equal(data['trial_indices'], expected)
        np.testing.assert_array_equal(data['labels'], self.behavior.acc1.iloc[expected])
        np.testing.assert_array_equal(data['train_epochs'].metadata.trial_key,
                                      data['test_epochs'].metadata.trial_key)
        self.assertEqual(data['metadata']['n_trials_common'], 61)
        self.assertEqual(len(data['metadata']['train_unpaired_trial_keys']), 1)
        self.assertEqual(len(data['metadata']['test_unpaired_trial_keys']), 1)

    def test_production_wide_schema_without_block_trial_keeps_all_nine_targets_aligned(self):
        # data_wide_wmPred.txt has id/id_sess and ordered rows, but no
        # block/trial columns. Original row indices and v2 EEG keys establish
        # the pairing; do not fabricate behavioral identifiers.
        self.behavior.drop(columns=['block', 'trial']).to_csv(
            self.behavior_dir / CS.BEHAVIOR_FILENAME, sep=';', index=False)
        self.rewrite('s1', lambda ep: ep[np.setdiff1d(np.arange(len(ep)), [1, 3])])
        self.rewrite('r1', lambda ep: ep[np.setdiff1d(np.arange(len(ep)), [2, 3])])
        removed = {'s1': {1, 3}, 'r1': {2, 3}, 's2': set()}
        cache = {}
        for spec in self.cross.condition_catalog():
            with self.subTest(condition=spec['condition']):
                data = self.cross.load_condition('sub79', spec, cache)
                absent = sorted(removed[spec['train_lock']] | removed[spec['test_lock']])
                expected = np.setdiff1d(np.arange(64), absent)
                labels = ((self.behavior.abs1 >= 1.).astype(int) if spec['target'] == 'w1'
                          else self.behavior[spec['target']])
                np.testing.assert_array_equal(data['trial_indices'], expected)
                np.testing.assert_array_equal(data['labels'], labels.iloc[expected])
                np.testing.assert_array_equal(data['train_epochs'].metadata.trial_key,
                                              data['test_epochs'].metadata.trial_key)
                self.assertNotIn('block', data['behavior'])
                self.assertNotIn('trial', data['behavior'])

    def test_optional_behavior_block_trial_still_must_agree_when_present(self):
        original = temporal_inputs._load_base
        for column in ('block', 'trial'):
            def altered(subject, spec, cache):
                values = original(subject, spec, cache)
                if spec['lock'] == 'r1':
                    values[1].loc[0, column] += 1
                return values
            with self.subTest(column=column), \
                    patch.object(temporal_inputs, '_load_base', side_effect=altered):
                with self.assertRaisesRegex(utils.TrialAlignmentError, column):
                    self.load_cross()

    def test_other_common_behavior_families_also_accept_production_wide_schema(self):
        self.behavior.drop(columns=['block', 'trial']).to_csv(
            self.behavior_dir / CS.BEHAVIOR_FILENAME, sep=';', index=False)
        families = ['confidence_conditioned', 'confidence_distance', 'gateabs2',
                    'confidence_by_difficulty']
        cache = {}
        for spec in self.cross.condition_catalog(families):
            with self.subTest(condition=spec['condition']):
                data = self.cross.load_condition('sub79', spec, cache)
                np.testing.assert_array_equal(data['train_epochs'].metadata.trial_key,
                                              data['test_epochs'].metadata.trial_key)
                self.assertNotIn('block', data['behavior'])
                self.assertNotIn('trial', data['behavior'])
                self.assertTrue(np.isfinite(data['labels']).all())

    def test_missing_canonical_behavior_provenance_names_the_missing_field(self):
        original = temporal_inputs._load_base
        for column in ('id', 'id_sess', '_temporal_trial_index', '_eeg_session',
                       '_epoch_trial_id', '_epoch_trial_key'):
            def altered(subject, spec, cache):
                values = list(original(subject, spec, cache))
                values[1] = values[1].drop(columns=[column])
                return tuple(values)
            with self.subTest(column=column), \
                    patch.object(temporal_inputs, '_load_base', side_effect=altered):
                with self.assertRaisesRegex(utils.TrialAlignmentError, column):
                    self.load_cross()

    def test_duplicate_keys_and_channel_reordering_are_errors(self):
        self.rewrite('r1', lambda ep: ep.reorder_channels(['Cz', 'Fz']))
        with self.assertRaises((utils.TrialAlignmentError, utils.BaselineDataError)):
            self.load_cross()
        self.rewrite('r1', lambda ep: ep.reorder_channels(['Fz', 'Cz']))
        def duplicate(ep):
            ep.metadata.loc[1, 'trial_key'] = ep.metadata.loc[0, 'trial_key']
            return ep
        self.rewrite('r1', duplicate)
        with self.assertRaises((utils.TrialAlignmentError, utils.BaselineDataError)):
            self.load_cross()

    def test_common_key_recording_or_trial_id_mismatch_is_an_error(self):
        original = temporal_inputs._load_base
        def altered(subject, spec, cache):
            values = original(subject, spec, cache)
            if spec['lock'] == 'r1':
                values[0].metadata.loc[0, 'recording'] = 'other_recording'
            return values
        with patch.object(temporal_inputs, '_load_base', side_effect=altered):
            with self.assertRaises(utils.TrialAlignmentError):
                self.load_cross()

    def test_common_behavior_identity_is_checked_before_label_selection(self):
        original = temporal_inputs._load_base
        def altered(subject, spec, cache):
            values = original(subject, spec, cache)
            if spec['lock'] == 'r1':
                values[1].loc[0, 'acc1'] = 1 - values[1].loc[0, 'acc1']
            return values
        with patch.object(temporal_inputs, '_load_base', side_effect=altered):
            with self.assertRaises(utils.TrialAlignmentError):
                self.load_cross()

    def test_gate_and_difficulty_filter_only_the_common_trials_once(self):
        self.rewrite('s1', lambda ep: ep[np.setdiff1d(np.arange(len(ep)), [1])])
        for family, subset, mask in (
            ('gateabs2', 'abs2_gt1', self.behavior.abs2.gt(1)),
            ('confidence_by_difficulty', 'easy', self.behavior.abs1.le(CS.DIFFICULTY_THRESHOLD)),
            ('confidence_by_difficulty', 'hard', self.behavior.abs1.gt(CS.DIFFICULTY_THRESHOLD))):
            with self.subTest(family=family, subset=subset):
                data = self.load_cross(family=family, subset=subset, target='acc2')
                expected = np.flatnonzero(mask)
                expected = expected[expected != 1]
                np.testing.assert_array_equal(data['trial_indices'], expected)
                np.testing.assert_array_equal(data['labels'], self.behavior.acc2.iloc[expected])
                self.assertEqual(len(data['test_epochs']), len(expected))

    def test_accuracy_needs_no_fit_parameter_or_other_target(self):
        self.behavior.drop(columns=['abs1', 'acc2']).to_csv(
            self.behavior_dir / CS.BEHAVIOR_FILENAME, sep=';', index=False)
        (self.behavior_dir / CS.FIT_PAR_FILENAME).unlink()
        data = self.load_cross()
        np.testing.assert_array_equal(data['labels'], self.behavior.acc1)
        with self.assertRaises(RuntimeError):
            self.load_cross(target='w1')

    def test_session_family_keeps_first_valid_w1_and_early_sessions(self):
        pd.DataFrame({'id': [79, 79], 'model': ['bayes', 'sub2'], 'w1': [.25, 1.]}).to_csv(
            self.behavior_dir / CS.FIT_PAR_FILENAME, sep=' ', index=False)
        data = self.load_cross(family='session_compare', target='w1', stage='early')
        self.assertEqual(len(data['labels']), 32)
        np.testing.assert_array_equal(data['labels'], np.ones(32, dtype=int))
        self.assertIn('first valid subject', data['label_definition'])
        self.assertEqual(set(data['eeg_sessions']), {'sess1', 'sess2'})
        self.assertEqual(data['metadata']['sub2_w1'], .25)

    def test_cache_isolation_and_catalog_validation(self):
        cache = {}
        spec = self.spec()
        first = self.cross.load_condition('sub79', spec, cache)
        first['train_epochs']._data[:] = 100.
        first['test_epochs']._data[:] = 100.
        first['behavior'].loc[:, 'acc1'] = 7
        again = self.cross.load_condition('sub79', spec, cache)
        np.testing.assert_array_equal(again['labels'], self.behavior.acc1)
        self.assertLess(again['test_epochs'].get_data(copy=False).max(), 1e-4)
        for key, value in (('test_lock', 's1'), ('model_kind', 'ridge'), ('seed_offset', 999)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.cross.load_condition('sub79', dict(spec, **{key: value}))

    def test_conditioned_accuracy_and_all_distances_use_shared_trial_targets(self):
        for subset, mask in (('high', self.behavior.abs1.ge(1.)), ('low', self.behavior.abs1.lt(1.))):
            data = self.load_cross(family='confidence_conditioned', target='acc2', subset=subset)
            np.testing.assert_array_equal(data['trial_indices'], np.flatnonzero(mask))
            np.testing.assert_array_equal(data['labels'], self.behavior.acc2.loc[mask])
        cache = {}
        for spec in self.cross.condition_catalog(['confidence_distance']):
            with self.subTest(condition=spec['condition']):
                data = self.cross.load_condition('sub79', spec, cache)
                column = spec['target'][:-len('_minus_w1')]
                np.testing.assert_array_equal(data['labels'], self.behavior[column].to_numpy() - 1.)
                self.assertEqual(data['label_definition'], column + ' - sub2.w1')

    def test_used_confidence_threshold_value_is_saved_as_a_scalar(self):
        for selection in (dict(target='w1'),
                          dict(family='confidence_conditioned', target='acc1', subset='high'),
                          dict(family='confidence_conditioned', target='acc2', subset='low'),
                          dict(family='confidence_distance', target='s1_minus_w1')):
            with self.subTest(selection=selection):
                data = self.load_cross(**selection)
                self.assertIsInstance(data['metadata']['sub2_w1'], float)
                self.assertEqual(data['metadata']['sub2_w1'], 1.)
                self.assertIn('w1_source', data['metadata'])
        self.assertNotIn('sub2_w1', self.load_cross()['metadata'])

    def test_empty_intersection_and_empty_behavior_subset_are_auditable(self):
        self.behavior['abs2'] = .5
        self.behavior.to_csv(self.behavior_dir / CS.BEHAVIOR_FILENAME, sep=';', index=False)
        with self.assertRaises(self.cross.InsufficientCondition):
            self.load_cross(family='gateabs2', subset='abs2_gt1')
        for session in (1, 2, 3, 4):
            self.rewrite('s1', lambda ep: ep[:8], session)
            self.rewrite('r1', lambda ep: ep[8:], session)
        with self.assertRaises(self.cross.InsufficientCondition):
            self.load_cross()

    def test_native_crop_axes_and_tolerances_are_preserved_per_lock(self):
        temporal_fixture.TemporalReaderTests.native_rate_fifs(self, 's2', 256)
        data = self.load_cross(test='s2', target='acc2')
        self.assertEqual(data['test_metadata']['crop_tolerance_s'], .51 / 256.)
        self.assertEqual(data['train_metadata']['crop_tolerance_s'], .51 / 100.)
        reference_spec = dict(self.spec(test='s2', target='acc2'), lock='s2')
        reference = temporal_inputs._load_base('sub79', reference_spec, {})[0]
        np.testing.assert_array_equal(data['test_epochs'].times, reference.times)
        np.testing.assert_allclose(data['test_epochs'].get_data(copy=False), reference.get_data(copy=False))


if __name__ == '__main__':
    unittest.main()
