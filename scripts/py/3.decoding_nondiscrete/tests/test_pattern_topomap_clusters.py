"""Automatic topomap windows must come from the matching successful group test."""
import contextlib
import hashlib
import importlib.util
import io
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
            '--group-root', str(self.group_root), '--input-root', str(self.pattern_root)] + list(extra))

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
        argv = ['31.0', '--group-root', str(self.group_root), '--input-root', str(self.pattern_root)] + list(extra)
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
        with patch.object(sys, 'argv', ['31.0']), \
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


if __name__ == '__main__':
    unittest.main()
