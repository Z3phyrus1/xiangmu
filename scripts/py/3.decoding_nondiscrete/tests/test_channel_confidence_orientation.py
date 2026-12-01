"""Preserve exact old AUC folds while exporting high-positive channel models."""
import argparse
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import mne
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import channel_attribution as core
import channel_attribution_cli as cli
import channel_attribution_group as group
import utils

DIRECTION_FIELDS = ('confidence_label_schema', 'positive_class', 'positive_class_value',
                    'negative_class', 'negative_class_value')


class ConfidenceChannelOrientationTests(unittest.TestCase):
    def setUp(self):
        self.high = np.tile([0, 1, 1], 20)
        rng = np.random.RandomState(71)
        self.X = rng.normal(size=(60, 2, 3))*1e-6
        self.X[:, 0, :] += self.high[:, None]*2e-6
        self.times = np.arange(3)/100.
        self.names = np.asarray(['C3', 'C4'])
        self.options = dict(n_splits=2, n_repeats=2, test_size=.2, random_state=12345,
                            c_value=1., max_iter=3000)
        self.old_rule = 'abs1 < sub2.w1 (w1=1)'
        self.new_rule = 'abs1 >= sub2.w1 (w1=1)'

    def computed(self, labels):
        return core.compute_channel_attribution(self.X, labels, self.times, self.names, **self.options)

    def test_actual_old_fits_preserve_every_auc_and_reverse_all_signed_fields(self):
        self.assertTrue(callable(getattr(core, 'orient_confidence_output', None)), 'Missing explicit confidence representation conversion')
        original = self.computed(1-self.high)
        before = {k: np.asarray(original[k]).copy() for k in ('patterns', 'filters', 'standardized_filters', 'intercepts', 'delta_auc')}
        result = core.orient_confidence_output(original, fit_label_definition=self.old_rule,
            output_label_definition=self.new_rule, fit_labels=1-self.high, output_labels=self.high)
        for key in ('patterns', 'filters', 'standardized_filters', 'intercepts'):
            np.testing.assert_allclose(result[key], -before[key], rtol=0., atol=0.)
            np.testing.assert_array_equal(original[key], before[key])
        for key in ('baseline_auc', 'permuted_auc', 'delta_auc'):
            np.testing.assert_array_equal(result[key], original[key])
        self.assertEqual(result['fit_label_definition'], self.old_rule)
        self.assertEqual(result['output_label_definition'], self.new_rule)
        self.assertEqual(result['fit_positive_class_meaning'], 'low')
        self.assertEqual(result['signed_output_multiplier'], -1)
        np.testing.assert_array_equal(result['fit_labels'], 1-self.high)
        np.testing.assert_array_equal(result['output_labels'], self.high)
        np.testing.assert_array_equal(result['classes'], [0, 1])

    def test_reference_uses_known_partition_but_rejects_changed_threshold_or_unknown_rule(self):
        request = dict(utils.resolve_decoding_request('sub1', 's1', 'w1', 'sliding'), label_definition=self.new_rule)
        reference = dict(request, label_definition=self.old_rule, n_trials=60,
                         cv_description=cli.cv_description(), times=self.times, scores_raw=np.full((100, 3), .6))
        for key in DIRECTION_FIELDS:
            reference.pop(key, None)
        result = cli.validate_reference(reference, request, self.times, n_trials=60)
        np.testing.assert_array_equal(result, reference['scores_raw'])
        for rule in ('abs1 < sub2.w1 (w1=2)', 'abs1 <= sub2.w1 (w1=1)', 'abs2 < sub2.w1 (w1=1)'):
            with self.subTest(rule=rule), self.assertRaises(ValueError):
                cli.validate_reference(dict(reference, label_definition=rule), request, self.times, n_trials=60)
        with self.assertRaises(ValueError):
            cli.validate_reference(dict(reference, positive_class='high'), request, self.times, n_trials=60)

    def test_signed_conversion_and_group_reject_different_actual_thresholds(self):
        self.assertTrue(callable(getattr(core, 'orient_confidence_output', None)))
        with self.assertRaisesRegex(ValueError, 'threshold|w1|rule'):
            core.orient_confidence_output(self.computed(1-self.high), fit_label_definition=self.old_rule,
                output_label_definition='abs1 >= sub2.w1 (w1=2)',
                fit_labels=1-self.high, output_labels=self.high)
        result = core.orient_confidence_output(self.computed(1-self.high), fit_label_definition=self.old_rule,
            output_label_definition=self.new_rule, fit_labels=1-self.high, output_labels=self.high)
        wrong = dict(result, output_label_definition='abs1 >= sub2.w1 (w1=2)',
                     label_definition='abs1 >= sub2.w1 (w1=2)', subject='sub1', decode_type='w1')
        with self.assertRaisesRegex(ValueError, 'threshold|w1|rule'):
            group.summarize_channel_attribution([wrong], [dict(cluster_index=0,cluster_p=.01,tmin=0.,tmax=.02)])

    def test_real_subject_replay_keeps_old_reference_bytes_and_strict_fold_baseline(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(cli.CS, 'DEFAULT_N_SPLITS', 2):
            root = Path(temporary)
            args = cli.build_arg_parser().parse_args(['--stage', 'subject', '--subject', 'sub1',
                '--load-data', 's1', '--decode-type', 'w1', '--score-root', str(root/'scores'),
                '--result-dir', str(root/'channel'), '--figure-dir', str(root/'figures'), '--n-repeats', '2'])
            computed = self.computed(1-self.high)
            request = utils.resolve_decoding_request('sub1', 's1', 'w1', 'sliding')
            source = cli._score_path(args, 'sub1', 's1', 'w1')
            source.parent.mkdir(parents=True)
            reference = dict(request, label_definition=self.old_rule, n_trials=60,
                cv_description=cli.cv_description(), times=self.times, scores_raw=computed['baseline_auc'],
                scores_mean=computed['baseline_auc'].mean(axis=0), behavior_sessions=['01'], eeg_sessions=['sess1'])
            for key in DIRECTION_FIELDS:
                reference.pop(key, None)
            np.savez_compressed(source, **reference)
            before = source.read_bytes()
            epochs = mne.EpochsArray(self.X, mne.create_info(self.names.tolist(), 100., 'eeg'), tmin=0., verbose=False)
            data = dict(epochs=epochs, beh_aligned=pd.DataFrame({'abs1':np.tile([.5, 1., 1.5], 20)}),
                        w1=1., behavior_sessions=['01'], keep_sessions=['sess1'])
            selection = dict(subjects=['sub1'], data=computed['baseline_auc'].mean(axis=0)[None, :],
                condition='s1_w1_sliding', times=self.times)
            with patch.object(cli.utils, 'load_selected_subject', return_value=data), \
                    patch.object(cli, '_configuration', return_value=({}, 'fixture')), contextlib.redirect_stdout(io.StringIO()):
                cli._run_subject(args, selection, {}, 'fixture', 'sub1', 's1', 'w1', np.arange(3), root/'channel'/'s1_w1_sliding')
            output = root/'channel'/'s1_w1_sliding'/'sub1'/f'sub1_s1_w1_channel_attribution_{cli.CATEGORY}.npz'
            with np.load(output, allow_pickle=False) as saved:
                for key in ('baseline_auc', 'permuted_auc', 'delta_auc'):
                    np.testing.assert_array_equal(saved[key], computed[key])
                np.testing.assert_allclose(saved['patterns'], -computed['patterns'], rtol=0., atol=0.)
                self.assertEqual(saved['fit_label_definition'].item(), self.old_rule)
                self.assertEqual(saved['label_definition'].item(), self.new_rule)
                self.assertEqual(saved['labels_sha256'].item(), cli.array_hash(self.high))
                self.assertEqual(saved['fit_labels_sha256'].item(), cli.array_hash(1-self.high))
            self.assertEqual(source.read_bytes(), before)
            wrong = computed['baseline_auc'].copy(); wrong[0, 0] += .01
            with self.assertRaisesRegex(ValueError, 'AUC'):
                cli.assert_baseline_matches(wrong, computed['baseline_auc'], np.arange(3))

    def test_group_requires_high_output_and_keeps_distinct_actual_fit_directions(self):
        intervals = [dict(cluster_index=0, cluster_p=.01, tmin=0., tmax=.02)]
        legacy = dict(self.computed(1-self.high), subject='sub1', decode_type='w1', label_definition=self.old_rule)
        with self.assertRaisesRegex(ValueError, 'confidence|orientation|high'):
            group.summarize_channel_attribution([legacy], intervals)
        self.assertTrue(callable(getattr(core, 'orient_confidence_output', None)))
        converted = dict(core.orient_confidence_output(legacy, fit_label_definition=self.old_rule,
            output_label_definition=self.new_rule, fit_labels=1-self.high, output_labels=self.high),
            subject='sub1', decode_type='w1', label_definition=self.new_rule)
        new = dict(core.orient_confidence_output(self.computed(self.high), fit_label_definition=self.new_rule,
            output_label_definition=self.new_rule, fit_labels=self.high, output_labels=self.high),
            subject='sub2', decode_type='w1', label_definition=self.new_rule)
        result = group.summarize_channel_attribution([converted, new], intervals, expected_subjects=['sub1', 'sub2'])
        self.assertEqual([row['fit_positive_class_meaning'] for row in result['confidence_provenance']], ['low', 'high'])
        corrupt = dict(converted, signed_output_multiplier=1)
        with self.assertRaisesRegex(ValueError, 'confidence|orientation|multiplier'):
            group.summarize_channel_attribution([corrupt, new], intervals)


if __name__ == '__main__':
    unittest.main()
