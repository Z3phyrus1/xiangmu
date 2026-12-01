"""Automatic topomap windows must come from the matching successful group test."""
import contextlib
import hashlib
import importlib.util
import io
from itertools import product
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CATEGORY = ROOT.name.split('3.decoding_', 1)[1]


def load(path):
    spec = importlib.util.spec_from_file_location('auto_patterns_' + path.stem.replace('.', '_'), path)
    module = importlib.util.module_from_spec(spec)
    with patch.object(Path, 'mkdir'):
        spec.loader.exec_module(module)
    return module


class AutomaticPatternClusterTests(unittest.TestCase):
    def setUp(self):
        self.module = load(ROOT / '31.0.group_pattern_topomaps.py')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.condition = 'r1_acc1_sliding'
        self.group_root = self.root / 'group'
        self.pattern_root = self.root / 'patterns'
        self.output_root = self.root / 'outputs'
        self.members = ['sub79', 'sub80', 'sub81']
        self.times = np.arange(6) / 100.
        self.cluster_rows = [dict(cluster_index=0, cluster_p=.01, start_index=0, end_index=1,
                                  start_time=.00, end_time=.01, n_timepoints=2),
                             dict(cluster_index=1, cluster_p=.05, start_index=2, end_index=2,
                                  start_time=.02, end_time=.02, n_timepoints=1),
                             dict(cluster_index=2, cluster_p=.02, start_index=4, end_index=5,
                                  start_time=.04, end_time=.05, n_timepoints=2)]

    def arguments(self, extra=()):
        return self.module.build_arg_parser().parse_args([
            '--group-root', str(self.group_root), '--input-root', str(self.pattern_root),
            '--load-data', 'r1', '--decode-type', 'acc1'] + list(extra))

    def write_group(self, rows=None, status='done', condition=None, alpha=.05):
        rows = self.cluster_rows if rows is None else rows
        condition = condition or self.condition
        folder = self.group_root / self.condition
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(folder / (self.condition + '_clusters_' + CATEGORY + '.csv'), index=False)
        p_values = np.asarray([row['cluster_p'] for row in rows])
        np.savez_compressed(folder / (self.condition + '_group_cluster_perm_' + CATEGORY + '.npz'),
                            condition=condition, subjects=self.members, times=self.times,
                            cluster_p_values=p_values, alpha=alpha)
        pd.DataFrame([dict(condition=condition, status=status, n_subjects=len(self.members),
                          subjects=','.join(self.members), n_clusters=len(p_values),
                          n_sig_clusters_p05=int((p_values < alpha).sum()),
                          min_cluster_p=float(p_values.min()) if p_values.size else np.nan)]).to_csv(
            self.group_root / (self.condition + '_summary_' + CATEGORY + '.csv'), index=False)

    def run_main(self, extra=()):
        argv = ['31.0', '--group-root', str(self.group_root), '--input-root', str(self.pattern_root),
                '--load-data', 'r1', '--decode-type', 'acc1'] + list(extra)
        with patch.object(sys, 'argv', argv), \
                patch.object(self.module, 'RESULT_ROOT', self.output_root), \
                patch.object(self.module, 'FIGURE_ROOT', self.root / 'figures'), \
                contextlib.redirect_stdout(io.StringIO()):
            return self.module.main()

    def test_no_arguments_are_required_and_defaults_keep_the_category(self):
        try:
            args = self.module.build_arg_parser().parse_args([])
        except SystemExit:
            self.fail('31.0 still requires tmin/tmax instead of reading the group clusters')
        self.assertIsNone(args.tmin)
        self.assertIsNone(args.tmax)
        self.assertTrue(str(self.module.GROUP_ROOT).endswith('group_sliding_permutation_cluster_' + CATEGORY))
        self.assertEqual((args.load_data, args.decode_type, args.decode_method), ('s1', 'w1', 'sliding'))

    def test_reads_only_strictly_significant_clusters_from_the_matching_condition(self):
        self.write_group()
        result = self.module.load_significant_group_clusters(self.arguments())
        self.assertEqual(result['subjects'], self.members)
        self.assertEqual([item['cluster_index'] for item in result['intervals']], [0, 2])
        self.assertEqual([(item['tmin'], item['tmax']) for item in result['intervals']], [(0., .01), (.04, .05)])

    def test_uses_the_alpha_saved_by_the_group_analysis(self):
        self.write_group(alpha=.02)
        result = self.module.load_significant_group_clusters(self.arguments())
        self.assertEqual([item['cluster_index'] for item in result['intervals']], [0])

    def test_direct_run_dispatches_each_cluster_with_group_subjects_and_separate_outputs(self):
        self.write_group()
        with patch.object(self.module, 'run_group_time_resolved_topomaps', return_value=[]) as draw:
            self.assertEqual(self.run_main(), 0)
        self.assertEqual(draw.call_count, 2)
        self.assertEqual([call.kwargs['tmin'] for call in draw.call_args_list], [0., .04])
        for call in draw.call_args_list:
            self.assertEqual(call.kwargs['subjects'], self.members)
            np.testing.assert_array_equal(call.kwargs['reference_times'], self.times)
        self.assertNotEqual(draw.call_args_list[0].kwargs['result_dir'], draw.call_args_list[1].kwargs['result_dir'])
        report = self.output_root / self.condition / ('auto_cluster_selection_' + CATEGORY + '.csv')
        saved = pd.read_csv(report)
        self.assertEqual(list(saved['status']), ['done', 'done'])
        self.assertEqual(list(saved['cluster_index']), [0, 2])

    def test_no_significant_clusters_skip_without_loading_patterns(self):
        rows = [dict(self.cluster_rows[0], cluster_p=.5)]
        self.write_group(rows)
        with patch.object(self.module, 'run_group_time_resolved_topomaps') as draw:
            self.assertEqual(self.run_main(), 0)
        draw.assert_not_called()
        report = self.output_root / self.condition / ('auto_cluster_selection_' + CATEGORY + '.csv')
        self.assertEqual(pd.read_csv(report)['status'].item(), 'no_significant_clusters')

    def test_empty_cluster_csv_is_valid_only_when_group_npz_has_no_clusters(self):
        self.write_group([])
        result = self.module.load_significant_group_clusters(self.arguments())
        self.assertEqual(result['intervals'], [])
        self.write_group()
        (self.group_root / self.condition / (self.condition + '_clusters_' + CATEGORY + '.csv')).write_text('\n')
        with self.assertRaisesRegex(ValueError, 'empty|Empty'):
            self.module.load_significant_group_clusters(self.arguments())

    def test_missing_or_failed_group_cannot_fall_back_to_arbitrary_times(self):
        with self.assertRaisesRegex(FileNotFoundError, '4.0'):
            self.module.load_significant_group_clusters(self.arguments())
        self.write_group(status='error')
        with self.assertRaisesRegex(ValueError, 'status|successful'):
            self.module.load_significant_group_clusters(self.arguments())

    def test_condition_or_cluster_metadata_mismatch_is_rejected(self):
        self.write_group(condition='s2_acc2_sliding')
        with self.assertRaises(ValueError):
            self.module.load_significant_group_clusters(self.arguments())
        self.write_group()
        csv_path = self.group_root / self.condition / (self.condition + '_clusters_' + CATEGORY + '.csv')
        rows = pd.read_csv(csv_path)
        rows.loc[0, 'cluster_p'] = .03
        rows.to_csv(csv_path, index=False)
        with self.assertRaises(ValueError):
            self.module.load_significant_group_clusters(self.arguments())
        self.write_group()
        rows = pd.read_csv(csv_path)
        rows.loc[0, 'end_time'] = .5
        rows.to_csv(csv_path, index=False)
        with self.assertRaises(ValueError):
            self.module.load_significant_group_clusters(self.arguments())

    def test_stale_success_summary_with_different_members_or_cluster_counts_is_rejected(self):
        summary_path = self.group_root / (self.condition + '_summary_' + CATEGORY + '.csv')
        changes = [{'subjects': 'sub10,sub11,sub12'}, {'n_clusters': 0},
                   {'n_sig_clusters_p05': 0}, {'min_cluster_p': .5}]
        for change in changes:
            with self.subTest(change=change):
                self.write_group()
                summary = pd.read_csv(summary_path)
                for key, value in change.items():
                    summary.loc[0, key] = value
                summary.to_csv(summary_path, index=False)
                with self.assertRaisesRegex(ValueError, 'summary|subject|cluster'):
                    self.module.load_significant_group_clusters(self.arguments())

    def test_manual_intervals_preserve_existing_custom_output_paths(self):
        with patch.object(self.module, 'run_group_time_resolved_topomaps', return_value=[]) as draw:
            self.assertEqual(self.run_main(['--tmin', '.1', '--tmax', '.2',
                                            '--figure-dir', str(self.root / 'manual_png'),
                                            '--result-dir', str(self.root / 'manual_npz')]), 0)
        self.assertEqual(draw.call_count, 1)
        self.assertEqual(draw.call_args.kwargs['figure_dir'], str(self.root / 'manual_png'))
        self.assertEqual(draw.call_args.kwargs['result_dir'], str(self.root / 'manual_npz'))
        self.assertNotIn('subjects', draw.call_args.kwargs)

    def test_partial_or_invalid_manual_interval_fails_before_plotting(self):
        for args in (['--tmin', '.1'], ['--tmax', '.2'], ['--tmin', '.3', '--tmax', '.2'],
                     ['--tmin', 'nan', '--tmax', '.2']):
            with self.subTest(args=args), patch.object(self.module, 'run_group_time_resolved_topomaps') as draw:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    self.run_main(args)
                draw.assert_not_called()

    def test_custom_or_legacy_inputs_need_matching_group_results_or_explicit_times(self):
        self.write_group()
        args = self.module.build_arg_parser().parse_args(['--input-root', str(self.pattern_root)])
        with self.assertRaisesRegex(ValueError, 'group-root|explicit'):
            self.module.load_significant_group_clusters(args)
        with self.assertRaises(ValueError):
            self.module.load_significant_group_clusters(self.arguments(['--legacy-discovery']))

    def test_a_plot_failure_is_reported_and_remaining_clusters_are_attempted(self):
        self.write_group()
        with patch.object(self.module, 'run_group_time_resolved_topomaps', side_effect=[RuntimeError('missing patterns'), []]) as draw:
            with self.assertRaisesRegex(RuntimeError, 'cluster'):
                self.run_main()
        self.assertEqual(draw.call_count, 2)
        report = self.output_root / self.condition / ('auto_cluster_selection_' + CATEGORY + '.csv')
        self.assertEqual(list(pd.read_csv(report)['status']), ['error', 'done'])

    def test_standard_w1_rejects_old_mean_added_pattern_schema(self):
        path = self.pattern_root / 'sub79' / ('sub79_s1_w1_sliding_patterns_' + CATEGORY + '.npz')
        path.parent.mkdir(parents=True)
        np.savez_compressed(path, sub='sub79', load_data='s1', decode_type='w1', decode_method='sliding',
            label_definition='abs1 >= sub2.w1 (w1=1)', epoch_pattern='clean_epochs_task1_ICA_*.fif',
            baseline=[-1.2, 0.], crop=[0., .05], resample_hz=100.,
            cv_description='synthetic', preprocessing_schema='s1-common-mean-v2',
            patterns=np.ones((5, 6)), times=self.times, ch_names=['Fp1', 'Fp2', 'C3', 'C4', 'Oz'], classes=[0, 1])
        with self.assertRaisesRegex(ValueError, 'schema|centered|refit|recompute'):
            self.module.load_subject_pattern(path, 'patterns')

    def test_formal_w1_refuses_arbitrary_sign_alignment_before_loading(self):
        with patch.object(self.module.utils, 'discover_standard_results') as discover:
            with self.assertRaisesRegex(ValueError, 'sign.align|sign|class'):
                self.module.run_group_time_resolved_topomaps(
                    input_root=self.pattern_root, pattern_prefix='patterns', tmin=0., tmax=.01,
                    figure_dir=self.root / 'png', result_dir=self.root / 'npz',
                    selected_load_data='s1', selected_decode_type='w1', sign_align=True)
        discover.assert_not_called()

    def test_failed_refresh_removes_only_owned_old_condition_figures(self):
        condition = self.root / 'figures' / self.condition
        own = condition / 'patterns_0.000_0.010s' / ('patterns_0.000_0.010s_time_resolved_panel_' + CATEGORY + '.png')
        own.parent.mkdir(parents=True)
        own.write_bytes(b'old uncorrected figure')
        note = own.parent / 'notes.png'
        note.write_bytes(b'keep unrelated image')
        other = self.root / 'figures/s2_acc1_sliding' / own.name
        other.parent.mkdir(parents=True)
        other.write_bytes(b'keep other condition')
        with self.assertRaises(FileNotFoundError):
            self.run_main()
        self.assertFalse(own.exists())
        self.assertTrue(note.exists())
        self.assertTrue(other.exists())

    def pattern_bundle(self, subject, times=None):
        return dict(subject=subject, patterns=np.arange(30).reshape(5, 6) + .1,
                    times=self.times if times is None else times, ch_names=np.array(['Fp1', 'Fp2', 'C3', 'C4', 'Oz']),
                    ch_pos=None, classes=np.array([0, 1]), standard_meta=None)

    def write_standard_pair(self, subject='sub79', lock='s1', target='w1', score_label=None,
                            pattern_label=None, pattern_changes=None, score_changes=None):
        folder = self.pattern_root / subject
        folder.mkdir(parents=True, exist_ok=True)
        core = subject + '_' + lock + '_' + target + '_sliding'
        score_path = folder / (core + '_scores_' + CATEGORY + '.npz')
        pattern_path = folder / (core + '_patterns_' + CATEGORY + '.npz')
        pattern_label = pattern_label or ('abs1 >= sub2.w1 (w1=1)' if target == 'w1' else target)
        score_label = score_label or pattern_label
        metadata = dict(sub=subject, load_data=lock, decode_type=target, decode_method='sliding',
                        label_definition=pattern_label, epoch_pattern='clean_epochs_' + lock + '_ICA_*.fif',
                        baseline=np.array([-1.2, 0.]), crop=np.array([0., .05]), resample_hz=100.,
                        cv_description='synthetic group integration', preprocessing_schema='s1-common-mean-v2',
                        n_trials=100, behavior_sessions=np.array(['sess1']), eeg_sessions=np.array(['sess1']))
        score = dict(metadata, label_definition=score_label, times=self.times,
                     scores_mean=np.full(6, .6), scores_raw=np.full((2, 6), .6))
        score.update(score_changes or {})
        np.savez_compressed(score_path, **score)
        pattern = dict(metadata, patterns=np.arange(30).reshape(5, 6) + .1, times=self.times,
                       ch_names=['Fp1', 'Fp2', 'C3', 'C4', 'Oz'], classes=[0, 1],
                       filters=np.ones((5, 6)), standardized_filters=np.ones((5, 6)), intercepts=np.zeros(6),
                       pattern_schema='centered-haufe-fixed-logreg-v2',
                       pattern_transform='sample_covariance_X_times_sensor_filter_no_mean',
                       pattern_fit_scope='all_trials_per_timepoint',
                       pattern_model_json=json.dumps(dict(scaler='StandardScaler', penalty='l1', solver='liblinear',
                           class_weight='balanced', C=float(self.module.CS.DEFAULT_LOGREG_C),
                           max_iter=int(self.module.CS.DEFAULT_MAX_ITER), random_state=int(self.module.CS.DEFAULT_RANDOM_STATE)),
                           sort_keys=True, separators=(',', ':')),
                       score_reference_file=score_path.name,
                       score_reference_sha256=hashlib.sha256(score_path.read_bytes()).hexdigest(),
                       score_fit_label_definition=score_label,
                       score_label_relation='binary_complement' if '<' in score_label and '>=' not in score_label else 'same',
                       score_model_validation='legacy_score_model_not_recorded',
                       score_trial_validation='legacy_count_sessions_time_only')
        pattern.update(pattern_changes or {})
        np.savez_compressed(pattern_path, **pattern)
        return pattern_path, score_path, pattern

    def test_centered_high_patterns_accept_explicit_complementary_legacy_auc(self):
        path, score, _ = self.write_standard_pair(score_label='abs1 < sub2.w1 (w1=1)')
        original = score.read_bytes()
        bundle = self.module.load_subject_pattern(path, 'patterns')
        self.assertEqual(bundle['pattern_metadata']['score_label_relation'], 'binary_complement')
        self.assertEqual(bundle['pattern_metadata']['score_model_validation'], 'legacy_score_model_not_recorded')
        self.assertEqual(score.read_bytes(), original)

    def test_schema_model_threshold_and_coarse_trial_mismatches_are_rejected(self):
        changes = [dict(pattern_changes={'pattern_transform': 'mean_added_inverse_transform'}),
                   dict(pattern_changes={'pattern_fit_scope': 'cross_validation_average'}),
                   dict(pattern_changes={'classes': [1, 0]}),
                   dict(pattern_changes={'pattern_model_json': json.dumps({'penalty': 'l2'})}),
                   dict(score_label='abs1 < sub2.w1 (w1=2)'),
                   dict(score_changes={'n_trials': 101}),
                   dict(score_changes={'eeg_sessions': np.array(['sess2'])}),
                   dict(score_changes={'crop': np.array([-.1, .05])})]
        for change in changes:
            with self.subTest(change=change):
                path, _, _ = self.write_standard_pair(**change)
                with self.assertRaises(ValueError):
                    self.module.load_subject_pattern(path, 'patterns')

    def test_score_archive_change_is_rejected_without_editing_it(self):
        path, score, _ = self.write_standard_pair()
        with score.open('ab') as handle:
            handle.write(b'changed')
        original = score.read_bytes()
        with self.assertRaisesRegex(ValueError, 'SHA256|changed'):
            self.module.load_subject_pattern(path, 'patterns')
        self.assertEqual(score.read_bytes(), original)

    def test_exact_trial_provenance_preserves_and_checks_saved_behavior_hash(self):
        path, score, pattern = self.write_standard_pair()
        behavior = score.with_name(score.name.replace('_scores_', '_behavior_')).with_suffix('.csv')
        behavior.write_text('_epoch_trial_key,decoding_label\nsub79:1,0\nsub79:2,1\n', encoding='utf-8')
        pattern.update(score_behavior_file=behavior.name,
                       score_behavior_sha256=hashlib.sha256(behavior.read_bytes()).hexdigest(),
                       score_trial_validation='aligned_trial_keys_and_saved_decoding_labels')
        np.savez_compressed(path, **pattern)
        loaded = self.module.load_subject_pattern(path, 'patterns')
        self.assertEqual(loaded['pattern_metadata']['score_trial_validation'], 'aligned_trial_keys_and_saved_decoding_labels')
        behavior.write_text('changed\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'behavior|SHA256'):
            self.module.load_subject_pattern(path, 'patterns')

    def test_plot_uses_exact_group_subjects_and_rejects_missing_patterns_or_wrong_axes(self):
        bundles = {Path(name): self.pattern_bundle(name) for name in self.members + ['sub99']}
        with patch.object(self.module.utils, 'discover_standard_results', return_value=(list(bundles), {})), \
                patch.object(self.module, 'load_subject_pattern', side_effect=lambda path, prefix: bundles[path]), \
                patch.object(self.module, '_build_info', return_value=None), \
                patch.object(self.module, '_save_time_resolved_outputs', return_value=[]) as save:
            kwargs = dict(input_root=self.pattern_root, pattern_prefix='patterns', tmin=0., tmax=.01,
                          figure_dir=self.root / 'png', result_dir=self.root / 'npz', subjects=self.members,
                          reference_times=self.times)
            self.module.run_group_time_resolved_topomaps(**kwargs)
            self.assertEqual(save.call_args.kwargs['subjects'], self.members)
            with self.assertRaisesRegex(ValueError, 'missing|Missing'):
                self.module.run_group_time_resolved_topomaps(**dict(kwargs, subjects=self.members + ['sub98']))
            with self.assertRaisesRegex(ValueError, 'time|axis'):
                self.module.run_group_time_resolved_topomaps(**dict(kwargs, reference_times=self.times + .01))

    def test_actual_4_group_outputs_feed_a_direct_run_and_real_topomap_exports(self):
        group = load(ROOT / '4.0.group_sliding_all_cluster.py')
        self.members = ['sub79', 'sub80', 'sub81', 'sub82', 'sub83', 'sub84']
        data = .65 + np.arange(6)[:, None] * .006 + np.arange(6)[None, :] * .001
        grouped = dict(subjects=self.members, data=data, times=self.times, skipped=[], rejected={})
        with patch.object(group, 'RESULT_ROOT', self.group_root), \
                patch.object(group, 'FIGURE_ROOT', self.root / 'group_png'), \
                patch.object(group, 'N_PERMUTATIONS', 64), \
                patch.object(group, 'load_standard_group_data', return_value=grouped), \
                patch.object(group, 'plot_condition'), \
                patch.object(sys, 'argv', ['4.0', '--load-data', 'r1', '--decode-type', 'acc1']), \
                contextlib.redirect_stdout(io.StringIO()):
            self.group_root.mkdir()
            group.main()
        for number, subject in enumerate(self.members + ['sub99']):
            folder = self.pattern_root / subject
            folder.mkdir(parents=True)
            bundle = self.pattern_bundle(subject)
            self.write_standard_pair(subject=subject, lock='r1', target='acc1',
                                     pattern_changes={'patterns': bundle['patterns'] + number * .1})
        with patch.object(sys, 'argv', ['31.0', '--load-data', 'r1', '--decode-type', 'acc1']), \
                patch.object(self.module, 'INPUT_ROOT', self.pattern_root), \
                patch.object(self.module, 'GROUP_ROOT', self.group_root), \
                patch.object(self.module, 'RESULT_ROOT', self.output_root), \
                patch.object(self.module, 'FIGURE_ROOT', self.root / 'topomaps'), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.module.main(), 0)
        outputs = list(self.output_root.rglob('*_time_resolved_group_patterns_' + CATEGORY + '.npz'))
        self.assertEqual(len(outputs), 1)
        with np.load(outputs[0], allow_pickle=False) as saved:
            self.assertEqual(list(saved['subjects']), self.members)
            self.assertEqual(saved['subject_patterns'].shape[0], 6)
            self.assertEqual(saved['pattern_schema'].item(), 'centered-haufe-fixed-logreg-v2')
            self.assertEqual(saved['score_model_validation'].item(), 'legacy_score_model_not_recorded')
            self.assertEqual(saved['score_trial_validation'].item(), 'legacy_count_sessions_time_only')
        panels = list((self.root / 'topomaps').rglob('*_time_resolved_panel_' + CATEGORY + '.png'))
        self.assertEqual(len(panels), 1)


class SustainedChannelStatisticsTests(unittest.TestCase):
    """Independent subject-level inference, independent of displayed map spacing."""

    @classmethod
    def setUpClass(cls):
        cls.module = load(ROOT / '31.0.group_pattern_topomaps.py')
        cls.times = np.arange(-2, 7) / 100.
        cls.bounds = (.01, .04)
        cls.interval = (cls.times >= cls.bounds[0]) & (cls.times <= cls.bounds[1])
        cls.names = np.array(['F3', 'F4', 'Cz', 'P3', 'P4', 'Oz', 'T7', 'T8'])

    def fixture(self):
        noise = np.random.RandomState(6154).normal(0., .3, (9, 8, len(self.times)))
        values = noise - noise.mean(axis=0, keepdims=True)
        inside = np.flatnonzero(self.interval)
        values[:, 0, self.interval] += 2.5
        values[:, 1, self.interval] -= 2.5
        values[:, 2, inside[:2]] += 2.2
        values[:, 2, inside[2:]] -= 2.3
        values[:, 4, inside[[0, 2, 3]]] += 2.1
        values[:, 5, :] = 0.
        values[:, 6, self.interval] += 2.4
        values[:, 6, inside[-1]] = 0.
        values[:, 7, ~self.interval] += 5.
        return values * 1e-9

    def calculate(self, values, times=None, bounds=None):
        return self.module.sustained_channel_statistics(
            values, self.times if times is None else times,
            *(self.bounds if bounds is None else bounds), n_permutations=1024,
        )

    @staticmethod
    def exact_reference(values):
        """Enumerate sign assignments without the production MNE inference call."""
        n_subjects = len(values)
        flat = values.reshape(n_subjects, -1)
        # The exact fixture has one zero channel; constant-magnitude columns
        # cannot have a finite t statistic under every permutation.
        eligible = np.ptp(np.abs(flat), axis=0) > 0
        samples = flat[:, eligible]

        def student_t(x):
            return x.mean(axis=0) / (x.std(axis=0, ddof=1) / np.sqrt(n_subjects))

        observed = np.zeros(flat.shape[1])
        p_values = np.ones(flat.shape[1])
        observed[eligible] = student_t(samples)
        # Global sign reversal leaves max |t| unchanged, so fix subject one.
        maxima = np.sort([
            np.abs(student_t(samples * np.array((1, *tail))[:, None])).max()
            for tail in product((-1, 1), repeat=n_subjects - 1)
        ])
        p_values[eligible] = (
            maxima[None, :] >= np.abs(observed[eligible, None])
        ).mean(axis=1)
        return observed.reshape(values.shape[1:]), p_values.reshape(values.shape[1:]), maxima

    def test_matches_all_256_exact_two_sided_sign_flips_over_full_fitted_domain(self):
        values = self.fixture()
        actual = self.calculate(values)
        expected_t, expected_p, expected_h0 = self.exact_reference(values)
        np.testing.assert_allclose(actual['pointwise_t_obs'], expected_t, atol=2e-12, rtol=2e-12)
        np.testing.assert_array_equal(actual['pointwise_pvalues'], expected_p)
        np.testing.assert_allclose(actual['h0_max_abs_t'], expected_h0, atol=2e-12, rtol=2e-12)
        np.testing.assert_array_equal(actual['tested_times'], self.times)
        np.testing.assert_array_equal(actual['interval_mask'], self.interval)
        self.assertEqual(actual['n_permutations_effective'], 256)

    def test_only_consistently_significant_positive_or_negative_channels_are_marked(self):
        result = self.calculate(self.fixture())
        np.testing.assert_array_equal(result['sustained_positive'], np.arange(8) == 0)
        np.testing.assert_array_equal(result['sustained_negative'], np.arange(8) == 1)
        # A channel can be significant throughout yet reverse its sign.
        self.assertTrue(np.all(result['pointwise_pvalues'][2, self.interval] < .05))
        self.assertTrue(np.any(result['pointwise_t_obs'][2, self.interval] > 0))
        self.assertTrue(np.any(result['pointwise_t_obs'][2, self.interval] < 0))
        # One nonsignificant sample in the middle defeats persistence, even
        # when a coarser display would omit that sample.
        inside = np.flatnonzero(self.interval)
        self.assertGreaterEqual(result['pointwise_pvalues'][4, inside[1]], .05)
        self.assertTrue(np.all(result['pointwise_pvalues'][4, inside[[0, 2, 3]]] < .05))
        self.assertFalse(result['sustained_positive'][4])
        self.assertFalse(result['sustained_negative'][4])

    def test_strong_effects_outside_the_interval_do_not_supply_sustained_markers(self):
        result = self.calculate(self.fixture())
        self.assertTrue(np.all(result['pointwise_pvalues'][7, ~self.interval] < .05))
        self.assertTrue(np.all(result['pointwise_pvalues'][7, self.interval] >= .05))
        self.assertFalse(result['sustained_positive'][7])
        self.assertFalse(result['sustained_negative'][7])
        # The max-|t| correction still includes those outside-window samples.
        self.assertEqual(result['pointwise_pvalues'].shape, (8, len(self.times)))
        _, expected_p, _ = self.exact_reference(self.fixture())
        np.testing.assert_array_equal(result['pointwise_pvalues'], expected_p)

    def test_degenerate_cells_are_unmarked_and_do_not_contaminate_other_cells(self):
        values = self.fixture()
        degenerate = np.zeros((len(values), 3, len(self.times)))
        degenerate[:, 1, :] = 10e-9
        degenerate[:, 2, :] = np.array([1, -1] * 4 + [1])[:, None] * 10e-9
        result = self.calculate(np.concatenate([values, degenerate], axis=1))
        baseline = self.calculate(values)
        np.testing.assert_allclose(result['pointwise_t_obs'][:8], baseline['pointwise_t_obs'])
        np.testing.assert_array_equal(result['pointwise_pvalues'][:8], baseline['pointwise_pvalues'])
        np.testing.assert_allclose(result['h0_max_abs_t'], baseline['h0_max_abs_t'])
        for key in ('sustained_positive', 'sustained_negative', 'valid_cell_mask'):
            self.assertFalse(result[key][8:].any())
        np.testing.assert_array_equal(result['pointwise_t_obs'][8:], 0.)
        np.testing.assert_array_equal(result['pointwise_pvalues'][8:], 1.)
        only_degenerate = self.calculate(degenerate)
        self.assertEqual(only_degenerate['h0_max_abs_t'].size, 0)
        self.assertFalse(only_degenerate['sustained_positive'].any())
        self.assertFalse(only_degenerate['sustained_negative'].any())
        np.testing.assert_array_equal(only_degenerate['pointwise_t_obs'], 0.)
        np.testing.assert_array_equal(only_degenerate['pointwise_pvalues'], 1.)

    def test_sensor_unit_rescaling_does_not_change_statistics_or_markers(self):
        baseline = self.calculate(self.fixture())
        scaled = self.calculate(self.fixture() * 1e6)
        for key in ('pointwise_t_obs', 'h0_max_abs_t'):
            np.testing.assert_allclose(scaled[key], baseline[key], atol=2e-12, rtol=2e-12)
        for key in ('pointwise_pvalues', 'sustained_positive', 'sustained_negative'):
            np.testing.assert_array_equal(scaled[key], baseline[key])

    def test_plot_spacing_never_subsamples_the_inference_input(self):
        values = self.fixture()
        subjects = ['sub%d' % (100 + i) for i in range(len(values))]
        bundles = {
            Path(subject): dict(subject=subject, patterns=values[i], times=self.times,
                                ch_names=self.names, ch_pos=None, classes=np.array([0, 1]),
                                standard_meta=None)
            for i, subject in enumerate(subjects)
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(self.module.utils, 'discover_standard_results', return_value=(list(bundles), {})), \
                    patch.object(self.module, 'load_subject_pattern', side_effect=lambda path, prefix: bundles[path]), \
                    patch.object(self.module, '_build_info', return_value=None), \
                    patch.object(self.module, '_save_time_resolved_outputs', return_value=[]) as save, \
                    patch.object(self.module, 'sustained_channel_statistics',
                                 wraps=self.module.sustained_channel_statistics) as statistics, \
                    contextlib.redirect_stdout(io.StringIO()):
                for lock, spacing in product(('s1', 'r1', 's2'), (10., 20.)):
                    self.module.run_group_time_resolved_topomaps(
                        input_root=root / 'patterns', pattern_prefix='patterns',
                        tmin=self.bounds[0], tmax=self.bounds[1], step_ms=spacing,
                        figure_dir=root / 'png', result_dir=root / 'npz', subjects=subjects,
                        selected_load_data=lock, selected_decode_type='w1',
                        channel_permutations=1024,
                    )
        self.assertEqual(statistics.call_count, 6)
        for call in statistics.call_args_list:
            np.testing.assert_array_equal(call.args[0], values)
            np.testing.assert_array_equal(call.args[1], self.times)
        for call in save.call_args_list:
            self.assertIsNotNone(call.kwargs['channel_statistics'])
            metadata = call.kwargs['pattern_metadata']
            self.assertEqual(metadata['category'], 'discrete')
            self.assertEqual(metadata['visualization_schema'], 'sliding-haufe-sustained-sign-v1')
        first, second = [call.kwargs for call in save.call_args_list[:2]]
        self.assertNotEqual(len(first['selected_times']), len(second['selected_times']))
        for key in ('pointwise_t_obs', 'pointwise_pvalues', 'sustained_positive', 'sustained_negative'):
            np.testing.assert_array_equal(first['channel_statistics'][key], second['channel_statistics'][key])

    def test_real_mne_topomap_draws_black_negative_marker_at_the_actual_sensor(self):
        statistics = self.calculate(self.fixture())
        info = self.module.mne.create_info(self.names.tolist(), 100., 'eeg')
        info.set_montage('standard_1020')
        mean = self.fixture().mean(axis=0)[:, self.interval].mean(axis=1)
        figure, axes = self.module.plt.subplots(1, 2)
        try:
            self.module.mne.viz.plot_topomap(
                mean, info, axes=axes[0], show=False, **self.module._channel_markers(statistics))
            self.module._draw_negative_markers(axes[0], statistics)
            white = [line for line in axes[0].lines if line.get_label() == '_sustained_channels']
            black = [line for line in axes[0].lines
                     if line.get_marker() == 'o' and line.get_markerfacecolor() == 'black']
            self.assertEqual(len(white), 1)
            self.assertEqual(white[0].get_markerfacecolor(), 'white')
            self.assertEqual(len(white[0].get_xdata()), 2)
            self.assertEqual(len(black), 1)
            self.assertEqual(len(black[0].get_xdata()), 1)
            # Obtain a control coordinate directly from MNE for F4 (channel 1),
            # independently of the implementation's union-mask indexing.
            self.module.mne.viz.plot_topomap(
                mean, info, axes=axes[1], show=False, mask=np.arange(8) == 1,
                mask_params=dict(marker='o', markerfacecolor='white',
                                 linestyle='None', label='_negative_control'))
            expected = next(line for line in axes[1].lines if line.get_label() == '_negative_control')
            np.testing.assert_allclose(black[0].get_xdata(), expected.get_xdata(), atol=1e-12)
            np.testing.assert_allclose(black[0].get_ydata(), expected.get_ydata(), atol=1e-12)
        finally:
            self.module.plt.close(figure)

    def test_formal_w1_does_not_label_coarse_sampling_as_ten_milliseconds(self):
        values = self.fixture()
        bundles = [dict(subject='sub%d' % i, patterns=values[i], times=self.times * 2,
                        ch_names=self.names, ch_pos=None, classes=np.array([0, 1]), standard_meta=None)
                   for i in range(len(values))]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(self.module.utils, 'discover_standard_results', return_value=(list(range(len(bundles))), {})), \
                    patch.object(self.module, 'load_subject_pattern', side_effect=lambda path, prefix: bundles[path]), \
                    patch.object(self.module, '_save_time_resolved_outputs') as save:
                with self.assertRaisesRegex(ValueError, '100 Hz|10 ms'):
                    self.module.run_group_time_resolved_topomaps(
                        root, 'patterns', .02, .06, root / 'png', root / 'npz',
                        selected_load_data='s1', selected_decode_type='w1')
                save.assert_not_called()


if __name__ == '__main__':
    unittest.main()
