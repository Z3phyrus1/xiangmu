"""Fail-closed proof of discrete, sustained-sign sliding pattern products.

All fixtures live in TemporaryDirectory; no EEG fits, plotting or Slurm calls.
"""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np


MODULE = Path(__file__).resolve().parents[1] / 'submit_centered_w1_patterns.py'


class SustainedPatternProofTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('centered_sustained_proof_test', MODULE)
        self.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.m)
        self.temp = tempfile.TemporaryDirectory(prefix='sustained proof ')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.plan = dict(root=str(self.root), categories=['discrete'],
                         channel_statistics=dict(n_permutations=128, alpha=.05, seed=17))
        self.times = np.array([-.005, 0., .005, .01, .015, .02])
        self.interval = dict(cluster_index=2, tmin=0., tmax=.02, cluster_p=.01)
        self.task = dict(category='discrete', condition='s1_w1_sliding', lock='s1',
                         subjects=['sub9', 'sub2', 'sub3'], times=self.times.tolist(),
                         intervals=[self.interval])
        self.stem = 'patterns_0.000_0.020s'
        self.result = self.root / 'results/decoding_pattern_topomaps_discrete/s1_w1_sliding' / self.stem
        self.figure = self.root / 'figures/decoding_pattern_topomaps_discrete/s1_w1_sliding' / self.stem
        self.result.mkdir(parents=True)
        self.figure.mkdir(parents=True)
        self.report = self.result.parent / 'auto_cluster_selection_discrete.csv'
        self.write_csv(self.report, [dict(condition=self.task['condition'], status='done', **self.interval)])
        full_mean = np.array([[1.] * 6, [-2.] * 6, [1.5] * 6])
        selected_indices = [1, 3, 5]
        selected = self.times[selected_indices]
        subject_patterns = full_mean[None, :, selected_indices] + np.array([-.2, 0., .2])[:, None, None]
        p_values = np.full((3, 6), .01)
        p_values[2, 2] = .2  # Not plotted at 10 ms, but must count for persistence.
        interval = self.times >= 0
        observed = np.sign(full_mean) * 99.
        observed[2, 2] = 80.
        self.payload = dict(
            pattern_schema=self.m.SCHEMA, pattern_transform=self.m.TRANSFORM,
            pattern_fit_scope=self.m.FIT_SCOPE, polarity='high_label_positive_low_label_negative',
            cluster_source='4.0_group_auc_cluster', classes=[0, 1],
            category='discrete', visualization_schema='sliding-haufe-sustained-sign-v1',
            sampling_step_ms=10.,
            channel_marker_semantics='white=positive_all_interval_samples;black=negative_all_interval_samples',
            pattern_prefix='patterns', tmin=0., tmax=.02,
            subjects=['sub2', 'sub3', 'sub9'], ch_names=['Fz', 'Cz', 'Pz'],
            selected_times=selected, selected_times_ms=selected * 1000.,
            subject_patterns=subject_patterns, sign_multipliers=np.ones((3, 3)),
            group_mean=subject_patterns.mean(axis=0),
            group_sem=subject_patterns.std(axis=0, ddof=1) / np.sqrt(3),
            common_vmax=2., channel_tested_times=self.times,
            channel_interval_mask=interval, channel_mean_pattern=full_mean,
            channel_pointwise_pvalues=p_values,
            channel_pointwise_t_obs=observed,
            channel_valid_cell_mask=np.ones((3, 6), dtype=bool),
            channel_sustained_positive=np.array([True, False, False]),
            channel_sustained_negative=np.array([False, True, False]),
            channel_h0_max_abs_t=np.arange(100, dtype=float),
            channel_alpha=.05, channel_n_permutations_requested=128,
            channel_n_permutations_effective=100, channel_seed=17,
            channel_correction_scope='all nondegenerate channel × fitted-time cells in this condition, two-sided max-|t|',
            channel_persistence_rule='corrected p < alpha and same mean sign at every fitted sample in the selected interval',
        )
        self.npz = self.result / (self.stem + '_time_resolved_group_patterns_discrete.npz')
        self.channel_csv = self.result / (self.stem + '_sustained_channels_discrete.csv')
        self.time_csv = self.result / (self.stem + '_channel_time_statistics_discrete.csv')
        self.save_payload()
        self.save_csvs()
        for tag in ('0000ms', '+0010ms', '+0020ms'):
            (self.figure / (self.stem + '_topo_' + tag + '_discrete.png')).write_bytes(b'fixture PNG')
        self.panel = self.figure / (self.stem + '_time_resolved_panel_discrete.png')
        self.panel.write_bytes(b'fixture panel PNG')

    def write_csv(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def save_payload(self):
        np.savez_compressed(self.npz, **self.payload)

    def save_csvs(self):
        p = self.payload
        mask = np.asarray(p['channel_interval_mask'])
        means = p['channel_mean_pattern']
        rows = []
        for index, channel in enumerate(p['ch_names']):
            positive, negative = p['channel_sustained_positive'][index], p['channel_sustained_negative'][index]
            rows.append(dict(channel=channel, sustained_positive=positive, sustained_negative=negative,
                marker='white' if positive else ('black' if negative else ''),
                interval_start_s=self.times[mask][0], interval_end_s=self.times[mask][-1],
                n_interval_samples=int(mask.sum()), min_mean_pattern=means[index, mask].min(),
                max_mean_pattern=means[index, mask].max(),
                worst_corrected_p=p['channel_pointwise_pvalues'][index, mask].max(),
                valid_at_all_interval_samples=p['channel_valid_cell_mask'][index, mask].all()))
        self.write_csv(self.channel_csv, rows)
        rows = []
        for channel_index, channel in enumerate(p['ch_names']):
            for time_index, time in enumerate(self.times):
                rows.append(dict(channel=channel, time_s=time, in_selected_interval=mask[time_index],
                    valid_test=p['channel_valid_cell_mask'][channel_index, time_index],
                    mean_pattern=means[channel_index, time_index],
                    t_obs=p['channel_pointwise_t_obs'][channel_index, time_index],
                    p_corrected=p['channel_pointwise_pvalues'][channel_index, time_index]))
        self.write_csv(self.time_csv, rows)

    def validate(self):
        return self.m.validate_group_output(self.plan, self.task)

    def test_valid_proof_hashes_stats_and_every_expected_frame(self):
        proof = self.validate()
        self.assertEqual(proof['status'], 'done')
        hashes = {item['path']: item['sha256'] for item in proof['outputs']}
        for path in [self.npz, self.channel_csv, self.time_csv, self.report, self.panel] + list(self.figure.glob('*_topo_*.png')):
            self.assertIn(str(path), hashes)
            self.assertEqual(hashes[str(path)], self.m.sha256(path))
        self.assertEqual(proof['visualization_schema'], 'sliding-haufe-sustained-sign-v1')
        self.assertEqual(proof['channel_statistics'], self.plan['channel_statistics'])

    def test_legacy_npz_without_sustained_statistics_is_rejected(self):
        self.payload = {key: value for key, value in self.payload.items() if not key.startswith('channel_')}
        self.save_payload()
        with self.assertRaises((RuntimeError, ValueError)):
            self.validate()

    def test_all_required_channel_fields_are_enforced(self):
        original = copy.deepcopy(self.payload)
        for key in original:
            if not key.startswith('channel_'):
                continue
            with self.subTest(field=key):
                self.payload = {name: value for name, value in original.items() if name != key}
                self.save_payload()
                with self.assertRaises((RuntimeError, ValueError)):
                    self.validate()

    def test_unplotted_nonsignificant_sample_forbids_white_marker(self):
        self.payload['channel_sustained_positive'][2] = True
        self.save_payload()
        with self.assertRaises((RuntimeError, ValueError)):
            self.validate()

    def test_unplotted_sign_reversal_forbids_white_marker(self):
        self.payload['channel_mean_pattern'][0, 2] = -1.
        self.save_payload()
        with self.assertRaises((RuntimeError, ValueError)):
            self.validate()

    def test_invalid_unplotted_cell_forbids_white_marker(self):
        self.payload['channel_valid_cell_mask'][0, 2] = False
        self.save_payload()
        with self.assertRaises((RuntimeError, ValueError)):
            self.validate()

    def test_saved_interval_cannot_omit_unplotted_samples(self):
        self.payload['channel_interval_mask'][2] = False
        self.save_payload()
        with self.assertRaises((RuntimeError, ValueError)):
            self.validate()

    def test_full_time_axis_must_equal_frozen_condition_times(self):
        self.payload['channel_tested_times'] = self.times + .001
        self.save_payload()
        with self.assertRaises((RuntimeError, ValueError)):
            self.validate()

    def test_full_statistics_shape_and_boolean_masks_are_checked(self):
        original = copy.deepcopy(self.payload)
        malformed = dict(channel_pointwise_pvalues=np.ones((3, 3)),
                         channel_pointwise_t_obs=np.full((3, 6), np.nan),
                         channel_mean_pattern=np.ones((2, 6)),
                         channel_valid_cell_mask=np.ones((3, 6), dtype=int),
                         channel_interval_mask=np.ones(6, dtype=int),
                         channel_sustained_positive=np.array([1, 0, 0]),
                         channel_sustained_negative=np.array([False, True]))
        for field, value in malformed.items():
            with self.subTest(field=field):
                self.payload = copy.deepcopy(original)
                self.payload[field] = value
                self.save_payload()
                with self.assertRaises((RuntimeError, ValueError)):
                    self.validate()

    def test_p_values_must_be_finite_probabilities(self):
        for value in (np.nan, np.inf, -.01, 1.01):
            with self.subTest(value=value):
                self.payload['channel_pointwise_pvalues'][0, 0] = value
                self.save_payload()
                with self.assertRaises((RuntimeError, ValueError)):
                    self.validate()

    def test_valid_tests_require_nonempty_max_t_null(self):
        self.payload['channel_h0_max_abs_t'] = np.array([], dtype=float)
        self.payload['channel_n_permutations_effective'] = 0
        self.save_payload()
        with self.assertRaises((RuntimeError, ValueError)):
            self.validate()

    def test_corrected_p_must_match_saved_two_sided_max_t_null(self):
        self.payload['channel_pointwise_pvalues'][0, 0] = .25
        self.save_payload()
        self.save_csvs()
        with self.assertRaises((RuntimeError, ValueError)):
            self.validate()

    def test_invalid_cells_keep_neutral_statistics_even_outside_interval(self):
        self.payload['channel_valid_cell_mask'][0, 0] = False
        self.save_payload()
        self.save_csvs()
        with self.assertRaises((RuntimeError, ValueError)):
            self.validate()

    def test_selected_times_must_follow_ten_ms_real_sample_selection(self):
        self.payload['selected_times'] = self.times[[1, 2, 5]]
        self.payload['selected_times_ms'] = self.payload['selected_times'] * 1000.
        self.save_payload()
        with self.assertRaises((RuntimeError, ValueError)):
            self.validate()

    def test_selected_subject_mean_must_match_full_statistics(self):
        self.payload['subject_patterns'][0, 0, 0] += .5
        self.save_payload()
        with self.assertRaises((RuntimeError, ValueError)):
            self.validate()

    def test_subject_time_shapes_and_polarity_metadata_are_checked(self):
        original = copy.deepcopy(self.payload)
        malformed = dict(subject_patterns=np.ones((2, 3, 3)), sign_multipliers=np.ones(3),
                         group_mean=np.ones((3, 2)), group_sem=np.ones((2, 3)),
                         subjects=['sub2', 'sub9', 'sub3'], polarity='arbitrary_sign',
                         pattern_prefix='wrong', tmax=.015,
                         category='nondiscrete', sampling_step_ms=20.,
                         visualization_schema='old', channel_marker_semantics='white=selected_time_only',
                         channel_alpha=.1, channel_n_permutations_requested=10000, channel_seed=12345)
        for field, value in malformed.items():
            with self.subTest(field=field):
                self.payload = copy.deepcopy(original)
                self.payload[field] = value
                self.save_payload()
                with self.assertRaises((RuntimeError, ValueError)):
                    self.validate()

    def test_every_frame_and_panel_are_required_with_no_stale_extra_frame(self):
        frame = self.figure / (self.stem + '_topo_+0010ms_discrete.png')
        frame.unlink()
        with self.assertRaises((RuntimeError, FileNotFoundError)):
            self.validate()
        frame.write_bytes(b'fixture PNG')
        self.panel.unlink()
        with self.assertRaises((RuntimeError, FileNotFoundError)):
            self.validate()
        self.panel.write_bytes(b'fixture panel PNG')
        (self.figure / (self.stem + '_topo_+0015ms_discrete.png')).write_bytes(b'stale')
        with self.assertRaises((RuntimeError, ValueError)):
            self.validate()

    def test_both_statistics_csvs_are_required(self):
        for path in (self.channel_csv, self.time_csv):
            path.unlink()
            with self.assertRaises((RuntimeError, FileNotFoundError)):
                self.validate()
            self.save_csvs()

    def test_statistics_csvs_must_match_saved_values(self):
        self.save_csvs()
        rows = self.m._rows(self.channel_csv)
        rows[0]['marker'] = 'black'
        self.write_csv(self.channel_csv, rows)
        with self.assertRaises((RuntimeError, ValueError)):
            self.validate()
        self.save_csvs()
        rows = self.m._rows(self.time_csv)
        rows[2]['p_corrected'] = .9
        self.write_csv(self.time_csv, rows)
        with self.assertRaises((RuntimeError, ValueError)):
            self.validate()

    def test_frozen_report_interval_is_checked(self):
        row = dict(condition=self.task['condition'], status='done', **self.interval)
        row['tmax'] = .01
        self.write_csv(self.report, [row])
        with self.assertRaises((RuntimeError, ValueError)):
            self.validate()

    def test_direct_execute_and_context_reject_nondiscrete_before_import(self):
        task = dict(self.task, category='nondiscrete')
        with patch.object(self.m, '_entry_module') as entry:
            with self.assertRaisesRegex(ValueError, 'discrete'):
                self.m.execute_entry(self.plan, self.root, task, 'group')
        entry.assert_not_called()
        with patch.object(self.m, '_load_module') as load:
            with self.assertRaisesRegex(ValueError, 'discrete'):
                with self.m.category_context(self.plan, self.root, 'nondiscrete'):
                    pass
        load.assert_not_called()

    def test_old_nondiscrete_worker_plans_are_rejected_before_execution(self):
        for task_category, categories in [('nondiscrete', ['discrete']), ('discrete', ['discrete', 'nondiscrete'])]:
            with self.subTest(task_category=task_category, categories=categories):
                plan = dict(self.plan, categories=categories,
                            tasks=dict(subject=[], group=[dict(self.task, category=task_category)]),
                            snapshot_sha256={}, protected_sha256={})
                path = self.root / 'plan.json'
                path.write_text(json.dumps(plan), encoding='utf-8')
                with patch.object(self.m, 'execute_entry', return_value=0) as execute, \
                        patch.object(self.m, 'validate_group_output', return_value={'status': 'done'}):
                    with self.assertRaisesRegex(ValueError, 'discrete'):
                        self.m.worker(path, 'group', 0)
                execute.assert_not_called()
                self.assertFalse((self.root / 'results/decoding_pattern_topomaps_nondiscrete').exists())

    def test_group_execution_explicitly_forwards_frozen_statistical_options(self):
        folder = self.root / 'snapshot/3.decoding_discrete'
        folder.mkdir(parents=True)
        from contextlib import contextmanager
        @contextmanager
        def context(*unused):
            yield folder
        seen = []
        module = types.SimpleNamespace(main=lambda: seen.extend(sys.argv))
        with patch.object(self.m, 'category_context', context), patch.object(self.m, '_entry_module', return_value=module), \
                patch.object(sys, 'argv', list(sys.argv)):
            self.m.execute_entry(self.plan, self.root, self.task, 'group')
        for flag, value in [('--channel-permutations', '128'), ('--channel-alpha', '0.05'), ('--channel-seed', '17')]:
            self.assertIn(flag, seen)
            self.assertEqual(seen[seen.index(flag) + 1], value)


if __name__ == '__main__':
    unittest.main(verbosity=2)
