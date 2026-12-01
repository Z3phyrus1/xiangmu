"""Exercise real MNE trial pairing before any cross-lock model is fitted."""
import importlib.util
from pathlib import Path
import unittest

import mne
import numpy as np
import pandas as pd


FOLDER = Path(__file__).resolve().parents[1]
SCRIPT = FOLDER / '48.0.single_subject_r1_s2_dot_line.py'


def load_core():
    spec = importlib.util.spec_from_file_location('r1_s2_pairing_test', str(SCRIPT))
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    return core


def synthetic(lock):
    """Two counterbalanced sessions with complete per-trial v2 provenance."""
    sessions = np.repeat([1, 2], 20)
    trials = np.tile(np.arange(20), 2)
    is_dot = sessions == 1  # sub18: odd subject+session means dot in Task 1.
    response = np.tile([1, 2], 20)
    s1 = np.where(is_dot, 10, 20) + response
    s2 = np.where(is_dot, 20, 10) + response
    recording = np.array(['record%d' % session for session in sessions])
    keys = np.array(['sub18:sess%d:record%d:%d' % (session, session, trial)
                     for session, trial in zip(sessions, trials)])
    md = pd.DataFrame(dict(subject='sub18', session=sessions, trial_id=trials,
                           trial_key=keys, recording=recording, n_trials=20,
                           lock=lock, s1_code=s1, s1off_code=s1+6, r1_code=response,
                           s2_code=s2, s2off_code=s2+6, r2_code=response,
                           s1_duration_s=.5, s1_offset_to_r1_s=.5,
                           r1_to_s2_s=1., idi_s=1., s2_duration_s=.5,
                           s2_offset_to_r2_s=.5, s1_to_r1_s=1., s2_to_r2_s=1.))
    for marker, offset in [('s1', 200), ('s1off', 250), ('r1', 300),
                           ('s2', 400), ('s2off', 450), ('r2', 500)]:
        md[marker + '_sample'] = trials * 1000 + offset
    tmin, n_times = (-.5, 81) if lock == 'r1' else (-.42, 73)
    # Each trial/channel/time has its own value, exposing silent row reordering.
    values = (np.arange(40)[:, None, None] * 10000
              + np.arange(2)[None, :, None] * 100
              + np.arange(n_times)[None, None, :]).astype(float) * 1e-9
    events = np.column_stack([np.arange(40)*1000+300,
                              np.zeros(40, dtype=int), response if lock == 'r1' else s2])
    info = mne.create_info(['Cz', 'Pz'], 100, ['eeg', 'eeg'])
    info.set_montage('standard_1020')
    epochs = mne.EpochsArray(values, info, events=events, metadata=md,
                             tmin=tmin, verbose=False)
    # Equality at the threshold is deliberate: it must remain the high class.
    abs1 = np.tile([.25, .5, .75, .25], 10)
    behavior = pd.DataFrame(dict(id=18, id_sess=['18_%d' % s for s in sessions],
                                abs1=abs1, acc1=1, acc2=response-1,
                                _eeg_session=['sess%d' % s for s in sessions],
                                _epoch_trial_id=trials, _epoch_trial_key=keys))
    return dict(epochs=epochs, beh_aligned=behavior, w1=.5,
                keep_sessions=['sess1', 'sess2'], behavior_sessions=['18_1', '18_2'])


def select_rows(data, rows):
    data['epochs'] = data['epochs'][rows]
    data['beh_aligned'] = data['beh_aligned'].iloc[rows].reset_index(drop=True)


class PairingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.core = load_core()

    def test_complete_metadata_channels_windows_and_equality_labels(self):
        left, right = synthetic('r1'), synthetic('s2')
        paired = self.core.pair_inputs(left, right, 'sub18')
        self.assertEqual(paired['X_train'].shape, (40, 2, 80))
        self.assertEqual(paired['X_test'].shape, (40, 2, 72))
        np.testing.assert_array_equal(paired['trial_keys'], left['epochs'].metadata['trial_key'])
        np.testing.assert_array_equal(paired['r1_original_indices'], np.arange(40))
        np.testing.assert_array_equal(paired['s2_original_indices'], np.arange(40))
        np.testing.assert_array_equal(paired['ch_names'], ['Cz', 'Pz'])
        np.testing.assert_array_equal(paired['ch_types'], ['eeg', 'eeg'])
        self.assertTrue(np.isfinite(paired['channel_positions']).all())
        np.testing.assert_array_equal(paired['labels'], np.tile([0, 1, 1, 0], 10))
        np.testing.assert_array_equal(paired['source_domains'], np.repeat(['dot', 'line'], 20))
        np.testing.assert_array_equal(paired['target_domains'], np.repeat(['line', 'dot'], 20))
        np.testing.assert_allclose(paired['train_times'], np.arange(-50, 30)/100.)
        np.testing.assert_allclose(paired['test_times'], np.arange(-42, 30)/100.)

    def test_independent_ica_deletions_and_reordered_s2_use_key_mapping(self):
        left, right = synthetic('r1'), synthetic('s2')
        # Different rejection lists plus a target permutation must not become
        # row truncation, trial loss, or shifted behavioral labels.
        select_rows(left, np.delete(np.arange(40), [1, 22]))
        select_rows(right, np.delete(np.arange(40), [4, 21])[::-1])
        paired = self.core.pair_inputs(left, right, 'sub18')
        expected_trials = np.delete(np.arange(40), [1, 4, 21, 22])
        expected_keys = synthetic('r1')['epochs'].metadata['trial_key'].to_numpy()[expected_trials]
        self.assertEqual(len(paired['labels']), 36)
        np.testing.assert_array_equal(paired['trial_keys'], expected_keys)
        a, b = paired['r1_original_indices'], paired['s2_original_indices']
        np.testing.assert_array_equal(left['epochs'].metadata.iloc[a]['trial_key'], expected_keys)
        np.testing.assert_array_equal(right['epochs'].metadata.iloc[b]['trial_key'], expected_keys)
        np.testing.assert_allclose(paired['X_train'], left['epochs'].get_data(copy=False)[a, :, :80])
        # S2 keeps its complete [-.42,.3) epoch, including all negative times.
        np.testing.assert_allclose(paired['X_test'], right['epochs'].get_data(copy=False)[b, :, :72])
        expected_abs1 = np.tile([.25, .5, .75, .25], 10)[expected_trials]
        np.testing.assert_array_equal(paired['abs1'], expected_abs1)
        np.testing.assert_array_equal(paired['labels'], expected_abs1 >= .5)
        audit = paired['trial_audit']
        self.assertEqual(audit.groupby(['lock', 'disposition']).size().to_dict(),
                         {('r1', 'missing_other_lock'): 2, ('r1', 'paired'): 36,
                          ('s2', 'missing_other_lock'): 2, ('s2', 'paired'): 36})

    def test_changed_behavior_or_threshold_is_rejected_before_fit(self):
        left, right = synthetic('r1'), synthetic('s2')
        right['beh_aligned'].loc[0, 'abs1'] = .75
        with self.assertRaisesRegex(ValueError, 'behavior differs'):
            self.core.pair_inputs(left, right, 'sub18')
        right = synthetic('s2')
        right['w1'] = .6
        with self.assertRaisesRegex(ValueError, 'thresholds differ'):
            self.core.pair_inputs(left, right, 'sub18')

    def test_changed_task_marker_or_duplicate_key_is_rejected_before_fit(self):
        left, right = synthetic('r1'), synthetic('s2')
        right['epochs'].metadata.loc[0, 's2_code'] = 11
        with self.assertRaises(ValueError):
            self.core.pair_inputs(left, right, 'sub18')
        right = synthetic('s2')
        right['epochs'].metadata.loc[1, 'trial_key'] = right['epochs'].metadata.loc[0, 'trial_key']
        right['beh_aligned'].loc[1, '_epoch_trial_key'] = right['epochs'].metadata.loc[0, 'trial_key']
        with self.assertRaises(ValueError):
            self.core.pair_inputs(left, right, 'sub18')

    def test_channel_order_types_positions_and_recording_must_match(self):
        for mutation in ('order', 'type', 'position', 'recording'):
            with self.subTest(mutation=mutation):
                left, right = synthetic('r1'), synthetic('s2')
                if mutation == 'order':
                    right['epochs'].reorder_channels(['Pz', 'Cz'])
                elif mutation == 'type':
                    right['epochs'].set_channel_types({'Pz': 'eog'}, verbose=False)
                elif mutation == 'position':
                    right['epochs'].info['chs'][0]['loc'][0] += .01
                else:
                    right['epochs'].metadata.loc[0, 'recording'] = 'other_recording'
                with self.assertRaises(ValueError):
                    self.core.pair_inputs(left, right, 'sub18')


if __name__ == '__main__':
    unittest.main()
