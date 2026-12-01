"""Independent-subject summaries of patterns and held-out channel dependence."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_module():
    spec = importlib.util.spec_from_file_location(
        'channel_attribution_group_tested', ROOT / 'channel_attribution_group.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bundle(subject, offset=0., times=None):
    times = np.asarray([0., .01, .02] if times is None else times)
    patterns = np.resize(np.array([[2., -2., 4.], [-1., 1., 3.]]), (2, len(times)))
    baseline = np.full((3, len(times)), .7)
    delta = np.empty((3, 2, len(times)))
    delta[:, 0, :] = .1 + offset
    delta[:, 1, :] = -.03 + offset
    return dict(subject=subject, patterns=patterns + offset, filters=patterns * 2,
                standardized_filters=patterns * 3, baseline_auc=baseline,
                permuted_auc=baseline[:, None, :] - delta, delta_auc=delta,
                times=times, ch_names=np.array(['C3', 'C4']), classes=np.array([0, 1]),
                schema='channel-attribution-v1', model_config='L1-balanced-C1',
                random_state=12345, n_repeats=10)


class ChannelAttributionGroupTests(unittest.TestCase):
    def setUp(self):
        if not (ROOT / 'channel_attribution_group.py').exists():
            self.fail('The channel-attribution group summarizer has not been implemented')
        self.module = load_module()
        self.bundles = [bundle('sub1'), bundle('sub2', .02)]
        self.intervals = [dict(cluster_index=0, cluster_p=.01, tmin=0., tmax=.01)]

    def summarize(self, **kwargs):
        return self.module.summarize_channel_attribution(
            self.bundles, self.intervals, **kwargs)

    def test_absolute_patterns_are_computed_before_time_and_subject_average(self):
        result = self.summarize()
        rows = result['subject_summary'].query("subject == 'sub1' and channel == 'C3'")
        self.assertEqual(float(rows.iloc[0]['signed_pattern_mean']), 0.)
        self.assertEqual(float(rows.iloc[0]['pattern_mean_abs']), 2.)
        group = result['group_summary'].query("channel == 'C3'").iloc[0]
        self.assertAlmostEqual(float(group['pattern_mean_abs_mean']), 2.)
        self.assertAlmostEqual(float(group['signed_pattern_mean_mean']), .01)

    def test_sem_uses_independent_subjects_and_preserves_negative_delta(self):
        # Split variance is deliberately large; the two subject means stay .1 and .12.
        self.bundles[0]['delta_auc'][:, 0, :] = np.array([0., .1, .2])[:, None]
        self.bundles[0]['permuted_auc'] = (
            self.bundles[0]['baseline_auc'][:, None, :] - self.bundles[0]['delta_auc'])
        rows = self.summarize()['group_summary'].set_index('channel')
        self.assertAlmostEqual(rows.loc['C3', 'delta_auc_mean'], .11)
        self.assertAlmostEqual(rows.loc['C3', 'delta_auc_sem'], .01)
        self.assertEqual(int(rows.loc['C3', 'n_subjects']), 2)
        self.assertAlmostEqual(rows.loc['C4', 'delta_auc_mean'], -.02)

    def test_exact_expected_cohort_is_required_and_order_is_explicit(self):
        with self.assertRaisesRegex(ValueError, 'cohort'):
            self.summarize(expected_subjects=['sub1', 'sub3'])
        result = self.summarize(expected_subjects=['sub2', 'sub1'])
        self.assertEqual(result['subjects'].tolist(), ['sub2', 'sub1'])
        self.bundles.append(copy.deepcopy(self.bundles[0]))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.summarize()

    def test_class_channel_time_and_model_mismatches_are_rejected(self):
        for key, changed in [('classes', np.array([1, 0])),
                             ('ch_names', np.array(['C4', 'C3'])),
                             ('times', np.array([0., .011, .02])),
                             ('model_config', 'L2-unbalanced-C1')]:
            with self.subTest(key=key):
                original = self.bundles[1][key]
                self.bundles[1][key] = changed
                with self.assertRaises(ValueError):
                    self.summarize()
                self.bundles[1][key] = original

    def test_invalid_arrays_and_inconsistent_delta_are_rejected(self):
        for key, changed in [('patterns', np.full((2, 3), np.nan)),
                             ('delta_auc', np.zeros((3, 3, 3))),
                             ('delta_auc', np.zeros((3, 2, 3))),
                             ('times', np.array([0., 0., .02]))]:
            with self.subTest(key=key, shape=np.shape(changed)):
                original = self.bundles[1][key]
                self.bundles[1][key] = changed
                with self.assertRaises(ValueError):
                    self.summarize()
                self.bundles[1][key] = original

    def test_preprocessing_and_permutation_provenance_cannot_differ_by_subject(self):
        for key, correct, wrong in [('baseline_source', 'common_s1', 'per_lock'),
                                    ('c_value', 1., 2.),
                                    ('permutation_unit', 'whole_channel_trajectory', 'timepoints'),
                                    ('config_fingerprint', 'common_config', 'different_config')]:
            with self.subTest(key=key):
                for item in self.bundles:
                    item[key] = correct
                self.bundles[1][key] = wrong
                with self.assertRaisesRegex(ValueError, 'configuration'):
                    self.summarize()
                for item in self.bundles:
                    item.pop(key)

    def test_model_convergence_warnings_are_preserved_without_treating_missing_as_zero(self):
        self.bundles[0]['convergence_warning_count'] = 3
        self.bundles[1]['convergence_warning_count'] = 1
        result = self.summarize()
        subject = result['subject_summary'].groupby('subject').first()
        self.assertIn('convergence_warning_count', subject.columns)
        self.assertEqual(subject['convergence_warning_count'].tolist(), [3, 1])
        self.assertTrue((result['group_summary']['convergence_warning_count_total'] == 4).all())
        self.assertTrue((result['group_summary']['n_subjects_with_convergence_warnings'] == 2).all())
        self.bundles[1].pop('convergence_warning_count')
        result = self.summarize()
        self.assertTrue(result['group_summary']['convergence_warning_count_total'].isna().all())
        self.assertTrue((result['group_summary']['n_subjects_with_convergence_metadata'] == 1).all())

    def test_every_fitted_time_sample_is_used_and_multiple_windows_are_separate(self):
        self.intervals = [dict(cluster_index=0, cluster_p=.01, tmin=0., tmax=.02),
                          dict(cluster_index=3, cluster_p=.02, tmin=.02, tmax=.02)]
        result = self.summarize()
        rows = result['subject_summary'].query("subject == 'sub1' and channel == 'C3'")
        self.assertEqual(rows['n_timepoints'].tolist(), [3, 1])
        np.testing.assert_allclose(rows['signed_pattern_mean'], [4. / 3., 4.])
        self.assertEqual(result['subject_metrics'].shape[:3], (2, 2, 2))

    def test_single_fitted_time_sample_and_zero_weights_are_valid(self):
        self.bundles = [bundle('sub1', times=[.1]), bundle('sub2', times=[.1])]
        for item in self.bundles:
            item['standardized_filters'][:] = 0.
        self.intervals = [dict(cluster_index=0, cluster_p=.01, tmin=.1, tmax=.1)]
        result = self.summarize()
        self.assertTrue((result['group_summary']['standardized_filter_mean_mean'] == 0).all())
        self.assertTrue((result['group_summary']['n_timepoints'] == 1).all())

    def test_outputs_are_tidy_and_include_readable_figures_and_npz_metadata(self):
        result = self.summarize()
        with tempfile.TemporaryDirectory() as temp:
            with self.assertWarnsRegex(RuntimeWarning, 'Topomap unavailable'):
                paths = self.module.write_group_outputs(
                    result, Path(temp) / 'results', Path(temp) / 'figures',
                    category='discrete', condition='r1_acc1_sliding')
            subject_csv = Path(paths['subject_csv'])
            group_csv = Path(paths['group_csv'])
            self.assertEqual(len(pd.read_csv(subject_csv)), 4)
            group = pd.read_csv(group_csv)
            self.assertIn('rank_delta_auc', group.columns)
            self.assertFalse(any('pvalue' in name or 'significant' in name for name in group.columns))
            with np.load(paths['group_npz'], allow_pickle=False) as archive:
                self.assertEqual(archive['subject_metrics'].shape[:3], (1, 2, 2))
                self.assertEqual(archive['subjects'].tolist(), ['sub1', 'sub2'])
                self.assertIn('descriptive', str(archive['interpretation']))
            self.assertTrue(all(Path(path).stat().st_size > 1000 for path in paths['figures']))

    def test_saved_positions_produce_topomaps_without_changing_channel_order(self):
        import mne
        names = ['F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'Cz']
        mapping = mne.channels.make_standard_montage('standard_1020').get_positions()['ch_pos']
        for item in self.bundles:
            for key in ('patterns', 'filters', 'standardized_filters'):
                item[key] = np.resize(item[key], (len(names), len(item['times'])))
            item['delta_auc'] = np.resize(item['delta_auc'], (3, len(names), len(item['times'])))
            item['permuted_auc'] = item['baseline_auc'][:, None, :] - item['delta_auc']
            item['ch_names'] = np.array(names)
            item['ch_pos'] = np.asarray([mapping[name] for name in names])
        result = self.summarize()
        self.assertEqual(self.module._topomap_positions(result, 'standard_1020')['ch_names'], names)
        with tempfile.TemporaryDirectory() as temp:
            paths = self.module.write_group_outputs(
                result, Path(temp) / 'results', Path(temp) / 'figures',
                category='discrete', condition='r1_acc1_sliding')
            self.assertEqual(len(paths['figures']), 2)
            self.assertTrue(all(Path(path).stat().st_size > 1000 for path in paths['figures']))


if __name__ == '__main__':
    unittest.main()
