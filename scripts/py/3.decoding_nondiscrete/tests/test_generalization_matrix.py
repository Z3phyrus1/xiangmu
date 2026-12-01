"""Small real-model tests for lock/target generalization, never real EEG."""
import contextlib
import importlib.util
import io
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


def load_script(name):
    spec = importlib.util.spec_from_file_location('matrix_test_' + name[:4], ROOT / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MatrixGeneralizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import generalization as gen
        cls.gen = gen

    def data(self, subject='sub79', train_lock='s1', test_lock='s2'):
        rng = np.random.RandomState(29 + int(subject[3:]))
        acc1 = np.tile([0, 1], 20)
        acc2 = np.tile([0, 0, 1, 1], 10)
        conf = np.tile([0, 1, 1, 0], 10)
        abs1 = np.where(conf, .5, 1.5)
        abs1[0] = 1.  # The fitted threshold itself belongs to high confidence.
        def ep(lock, n_times):
            values = rng.normal(size=(40, 2, n_times)) * 1e-6
            values[:, 0, :] += acc1[:, None] * 2e-6
            metadata = pd.DataFrame({'lock': lock, 'trial_id': np.arange(40),
                                     'trial_key': [f'{subject}:sess1:rec:{i}' for i in range(40)],
                                     'n_trials': 40, 'recording': 'rec',
                                     's1b_schema': 's1-common-mean-v2', 's1b_applied': False,
                                     's1b_start_s': -1.2, 's1b_end_s': 0.,
                                     's1b_uV__Cz': 0., 's1b_uV__Pz': 0.})
            return mne.EpochsArray(values, mne.create_info(['Cz', 'Pz'], 100, 'eeg'),
                                   tmin=-.01, metadata=metadata, verbose=False)
        return {'subject': subject, 'train_epochs': ep(train_lock, 3),
                'test_epochs': ep(test_lock, 4), 'train_lock': train_lock, 'test_lock': test_lock,
                'beh_aligned': pd.DataFrame({'acc1': acc1, 'acc2': acc2,
                                            'abs1': abs1}),
                'w1': 1., 'behavior_sessions': ['79_1'], 'keep_sessions': ['sess1']}

    def export(self, root, subject='sub79', target='acc1', period='all', train='s1', test='s2'):
        return self.gen.run_condition(self.data(subject, train, test), target,
                                      root / 'results', root / 'figures',
                                      session_set=period, n_splits=2, test_size=.25,
                                      random_state=17, n_jobs=1, estimator_kind='fixed_l2')

    def confidence_archive(self, root, subject='sub79', rule='abs1 >= sub2.w1', period='all', **changes):
        """Write a complete small ROC-AUC archive, with independently fixed values."""
        mean = np.array([[.6, .65, .7, .55], [.55, .6, .65, .7], [.7, .55, .6, .65]])
        payload = dict(generalization_schema='paired-cross-lock-v2', data_category=self.gen.CATEGORY,
                       preprocessing_schema='s1-common-mean-v2', subject=subject,
                       train_lock='s1', test_lock='s2', decode_type='w1', session_set=period,
                       status='done', message='', trial_filter='all_aligned_trials',
                       alignment_method='v2_trial_id_behavior_row_order', label_definition=rule,
                       cv_description='paired_StratifiedShuffleSplit_disjoint_trial_indices',
                       estimator_kind='fixed_l2', fit_par_model='sub2', sub2_w1=1.,
                       n_splits=2, test_size=.25, random_state=17, ch_names=np.array(['Cz', 'Pz']),
                       times_train=np.array([-.01, 0., .01]), times_test=np.array([-.01, 0., .01, .02]),
                       train_baseline=np.array([-1.2, 0.]), test_baseline=np.array([-1.2, 0.]),
                       train_crop=np.array([-.01, .01]), test_crop=np.array([-.01, .02]),
                       train_actual_window=np.array([-.01, .01]), test_actual_window=np.array([-.01, .02]),
                       train_resample_hz=100., test_resample_hz=100.,
                       scores_raw=np.stack([mean - .01, mean + .01]), scores_mean=mean,
                       labels=np.array([0, 1, 0, 1, 0, 1, 0, 1]),
                       trial_keys=np.array([f'{subject}:sess1:rec:{i}' for i in range(8)]),
                       cv_train_indices=np.array([[0, 1, 2, 3, 4, 5], [2, 3, 4, 5, 6, 7]]),
                       cv_test_indices=np.array([[6, 7], [0, 1]]))
        payload.update(changes)
        folder = root / 'results' / subject
        if period != 'all':
            folder = folder / period
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / self.gen.result_filename(subject, 's1', 's2', 'w1', period)
        np.savez_compressed(path, **payload)
        return path

    def test_default_jobs_cover_three_forward_pairs_and_three_targets(self):
        jobs = self.gen.iter_conditions()
        self.assertEqual(set(jobs), {(left, right, label)
                                    for left, right in (('s1', 'r1'), ('s1', 's2'), ('r1', 's2'))
                                    for label in ('acc1', 'acc2', 'w1')})
        self.assertEqual(len(jobs), 9)
        for args in ((('bad',), ('s2',)), (('s1', 's1'), ('s2',)), ((), ('s2',)),
                     (('r1',), ('s1',)), (('s2',), ('s1',)), (('s2',), ('r1',))):
            with self.assertRaises(ValueError):
                self.gen.iter_conditions(*args)

    def test_pair_alignment_accepts_s1_and_rejects_wrong_lock_or_trial_key(self):
        import utils
        data = self.data()
        aligned = utils.validate_generalization_pair(data['train_epochs'], data['test_epochs'],
                                                     data['beh_aligned'], 'sess1', 's1', 's2')
        self.assertEqual(len(aligned), 40)
        with self.assertRaises(utils.TrialAlignmentError):
            utils.validate_generalization_pair(data['train_epochs'], data['test_epochs'],
                                                data['beh_aligned'], 'sess1', 'r1', 's2')
        data['test_epochs'].metadata.loc[0, 'trial_key'] = 'wrong'
        with self.assertRaises(utils.TrialAlignmentError):
            utils.validate_generalization_pair(data['train_epochs'], data['test_epochs'],
                                                data['beh_aligned'], 'sess1', 's1', 's2')

    def test_real_fits_export_each_target_and_disjoint_train_test_trials(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for target in ('acc1', 'acc2', 'w1'):
                path = self.export(root, target=target)
                self.assertTrue(path.name.endswith('_' + self.gen.CATEGORY + '.npz'))
                with np.load(path, allow_pickle=False) as saved:
                    self.assertEqual(saved['scores_raw'].shape, (2, 3, 4))
                    self.assertEqual(saved['decode_type'].item(), target)
                    expected = self.data()['beh_aligned']
                    y = (expected.abs1.to_numpy() >= 1).astype(int) if target == 'w1' else expected[target].to_numpy()
                    np.testing.assert_array_equal(saved['labels'], y)
                    self.assertEqual(saved['label_definition'].item(), 'abs1 >= sub2.w1' if target == 'w1' else target)
                    for train, test in zip(saved['cv_train_indices'], saved['cv_test_indices']):
                        self.assertEqual(len(np.intersect1d(train, test)), 0)
                    self.gen.validate_result(saved, 'sub79', 's1', 's2', target, 'all')

    def test_legacy_w1_requires_explicit_pure_auc_compatibility(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = self.confidence_archive(root, rule='abs1 < sub2.w1')
            with np.load(path, allow_pickle=False) as saved:
                with self.assertRaises(ValueError):
                    self.gen.validate_result(saved, 'sub79', 's1', 's2', 'w1')
                self.gen.validate_result(saved, 'sub79', 's1', 's2', 'w1', allow_auc_polarity_compat=True)
            accuracy = self.confidence_archive(root, decode_type='acc1', label_definition='abs1 < sub2.w1')
            with np.load(accuracy, allow_pickle=False) as saved:
                with self.assertRaises(ValueError):
                    self.gen.validate_result(saved, 'sub79', 's1', 's2', 'acc1', allow_auc_polarity_compat=True)

    def test_w1_group_accepts_known_auc_partition_without_rewriting_source_archives(self):
        rules = ['abs1 < sub2.w1', 'abs1 >= sub2.w1']
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for period in ('all', 'early', 'late'):
                with self.subTest(period=period):
                    paths = [self.confidence_archive(root, subject, rule, period)
                             for subject, rule in zip(('sub79', 'sub80'), rules)]
                    unknown = self.confidence_archive(root, 'sub81', 'abs1 <= sub2.w1', period)
                    original = {path: path.read_bytes() for path in [*paths, unknown]}
                    group = self.gen.load_group(root / 'results', 's1', 's2', 'w1', period)
                    self.assertEqual(group['subjects'], ['sub79', 'sub80'])
                    self.assertEqual(group['data'].shape, (2, 3, 4))
                    metadata = group['generalization_metadata']
                    self.assertEqual(metadata['label_definition'], 'abs1 < sub2.w1 | abs1 >= sub2.w1')
                    self.assertEqual(metadata['confidence_auc_partition'], 'abs1 < sub2.w1 | abs1 >= sub2.w1')
                    self.assertEqual(metadata['source_confidence_rules'].tolist(), rules)
                    self.assertEqual(metadata['source_confidence_polarities'].tolist(), ['legacy_low_lt', 'high_ge'])
                    self.assertEqual(metadata['source_confidence_files'].tolist(), [str(path) for path in paths])
                    self.assertEqual([row['subject'] for row in group['metadata_warnings']], ['sub79'])
                    self.assertIn(rules[0], group['metadata_warnings'][0]['reason'])
                    self.assertEqual([row['subject'] for row in group['skipped']], ['sub81'])
                    self.assertIn('Unknown confidence', group['skipped'][0]['reason'])
                    for path, before in original.items():
                        self.assertEqual(path.read_bytes(), before)

    def test_auc_compatibility_rejects_unknown_contradictory_and_nonfinite_confidence_rules(self):
        cases = [dict(rule='abs1 <= sub2.w1'),
                 dict(rule='high=1 if abs1 >= w1; low=0 if abs1 >= w1'),
                 dict(rule='abs1 < sub2.w1 (w1=nan)'),
                 dict(rule='abs1 < sub2.w1 (w1=inf)'),
                 dict(rule='abs1 < sub2.w1', confidence_rule='abs1 >= sub2.w1'),
                 dict(rule='abs1 < sub2.w1', confidence_polarity='high_ge'),
                 dict(rule='abs1 < sub2.w1 (w1=2)'),
                 dict(rule='abs1 < sub2.w1 (w 1=2)'),
                 dict(rule='abs1 < sub2.w1', confidence_rule='abs1 < sub2.w1 (w1=2)'),
                 dict(rule='abs1 < sub2.w1', sub2_w1=np.nan),
                 dict(rule='abs1 < sub2.w1', sub2_w1=np.inf)]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for changes in cases:
                with self.subTest(changes=changes):
                    path = self.confidence_archive(root, **changes)
                    with np.load(path, allow_pickle=False) as saved:
                        with self.assertRaises(ValueError):
                            self.gen.validate_result(saved, 'sub79', 's1', 's2', 'w1', allow_auc_polarity_compat=True)
                    self.assertEqual(self.gen.load_group(root / 'results', 's1', 's2', 'w1')['subjects'], [])

    def test_auc_compatibility_preserves_result_identity_matrix_and_cv_checks(self):
        cases = [dict(preprocessing_schema='old'), dict(train_lock='r1'),
                 dict(generalization_schema='old'), dict(cv_description='unpaired'),
                 dict(scores_mean=np.full((3, 4), np.nan)),
                 dict(scores_raw=np.full((2, 3, 4), .9)),
                 dict(cv_test_indices=np.array([[0, 7], [0, 1]])),
                 dict(trial_keys=np.array(['same'] * 8)), dict(labels=np.array([0, 1]))]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for changes in cases:
                with self.subTest(changes=changes):
                    path = self.confidence_archive(root, rule='abs1 < sub2.w1', **changes)
                    with np.load(path, allow_pickle=False) as saved:
                        with self.assertRaises(ValueError):
                            self.gen.validate_result(saved, 'sub79', 's1', 's2', 'w1', allow_auc_polarity_compat=True)

    def test_auc_compatibility_requires_binary_labels_and_two_classes_in_each_cv_partition(self):
        cases = [np.array([0, 1, 0, 1, 0, 1, 0, np.nan]),
                 np.array([0, 1, 0, 1, 0, 1, 0, np.inf]),
                 np.array([0, 1, 0, 1, 0, 1, 0, 2]),
                 np.array([[0], [1], [0], [1], [0], [1], [0], [1]]),
                 np.ones(8),
                 np.array([1, 1, 0, 1, 0, 1, 0, 0]),  # First held-out split has only 0.
                 np.array([0, 0, 0, 0, 0, 0, 1, 1])]  # First training split has only 0.
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for labels in cases:
                with self.subTest(labels=labels):
                    path = self.confidence_archive(root, rule='abs1 < sub2.w1', labels=labels)
                    with np.load(path, allow_pickle=False) as saved:
                        with self.assertRaises(ValueError):
                            self.gen.validate_result(saved, 'sub79', 's1', 's2', 'w1', allow_auc_polarity_compat=True)
                    self.assertEqual(self.gen.load_group(root / 'results', 's1', 's2', 'w1')['subjects'], [])

    def test_auc_compatibility_preserves_group_configuration_and_time_checks(self):
        cases = [dict(random_state=99), dict(train_baseline=np.array([-.2, 0.])),
                 dict(times_test=np.array([-.02, -.01, 0., .01]))]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            self.confidence_archive(root, rule='abs1 < sub2.w1')
            for changes in cases:
                with self.subTest(changes=changes):
                    self.confidence_archive(root, 'sub80', **changes)
                    group = self.gen.load_group(root / 'results', 's1', 's2', 'w1')
                    self.assertEqual(group['subjects'], ['sub79'])
                    self.assertIn('configuration/times', group['skipped'][0]['reason'])

    def test_acc2_does_not_require_confidence_inputs(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            data = self.data()
            data['w1'] = None
            data['beh_aligned'] = data['beh_aligned'].drop(columns='abs1')
            path = self.gen.run_condition(data, 'acc2', root / 'results', root / 'figures',
                                          n_splits=2, test_size=.25, estimator_kind='fixed_l2')
            self.assertTrue(path.is_file())

    def test_failed_label_is_audited_and_other_targets_continue(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            data = self.data()
            data['beh_aligned']['acc1'] = 1
            outputs = self.gen.run_targets(data, ('acc1', 'acc2'), root / 'results', root / 'figures',
                                           n_splits=2, test_size=.25, estimator_kind='fixed_l2')
            self.assertEqual(len(outputs), 2)
            with np.load(outputs[0]) as saved:
                self.assertEqual(saved['status'].item(), 'skipped')
            with np.load(outputs[1]) as saved:
                self.assertEqual(saved['status'].item(), 'done')

    def test_group_discovery_keeps_pairs_targets_and_periods_separate(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for subject in ('sub79', 'sub80', 'sub81'):
                self.export(root, subject)
            self.export(root, 'sub82', target='acc2')
            self.export(root, 'sub83', period='early')
            self.export(root, 'sub84', train='r1')
            group = self.gen.load_group(root / 'results', 's1', 's2', 'acc1', 'all')
            self.assertEqual(group['subjects'], ['sub79', 'sub80', 'sub81'])
            self.assertEqual(group['data'].shape, (3, 3, 4))
            self.assertEqual(group['generalization_metadata']['estimator_kind'].item(), 'fixed_l2')
            self.assertEqual(group['generalization_metadata']['cv_random_state'].item(), 17)
            path = self.export(root, 'sub85')
            with np.load(path) as saved:
                bundle = {key: saved[key] for key in saved.files}
            bundle['decode_type'] = 'acc2'
            np.savez_compressed(path, **bundle)
            group = self.gen.load_group(root / 'results', 's1', 's2', 'acc1', 'all')
            self.assertEqual(len(group['subjects']), 3)
            rejected = [row for row in group['skipped'] if row['subject'] == 'sub85']
            self.assertEqual(len(rejected), 1)
            self.assertIn('decode_type', rejected[0]['reason'])

    def test_existing_entrypoints_expose_pair_and_target_selection(self):
        single = load_script('27.0.single_subject_cross_lock_generalization.py')
        args = single.build_arg_parser().parse_args(['--analysis', 'generalization',
                                                    '--train-lock', 's1', '--test-lock', 's2',
                                                    '--gen-decode-types', 'acc2'])
        self.assertEqual((args.train_lock, args.test_lock, args.gen_decode_types), (['s1'], ['s2'], ['acc2']))
        for filename in ('28.0.group_cross_lock_generalization_cluster.py',
                         '30.0.group_cross_lock_generalization_session_compare_cluster.py'):
            group = load_script(filename)
            args = group.build_arg_parser().parse_args(['--train-lock', 's1', '--test-lock', 's2'])
            self.assertEqual(args.train_lock, ['s1'])

    def test_generators_render_one_pair_and_target_and_copy_the_dependency(self):
        standard = load_script('27.1.generate_jobs_cross_lock_generalization.py')
        session = load_script('29.1.generate_jobs_cross_lock_generalization_session_compare.py')
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            with patch.object(standard, 'decode_method', 'generalization'):
                bundle = standard.generate_subject_bundle(['sub79'], root / 'all')
            session_bundle = session.generate_subject_bundle(['sub79'], root / 'session')
            for output, count in ((bundle, 9), (session_bundle, 18)):
                scripts = sorted(output.glob('decode_*.py'))
                self.assertEqual(len(scripts), count)
                self.assertTrue((output / 'generalization.py').is_file())
                for script in scripts:
                    source = script.read_text(encoding='utf-8')
                    compile(source, str(script), 'exec')
                    self.assertIn('gen_train_locks = (', source)
                    self.assertIn('gen_decode_types = (', source)
                    self.assertTrue(script.stem.endswith('_' + self.gen.CATEGORY))
                    module = load_script_path(script)
                    with patch.object(sys, 'argv', ['decode']):
                        args = module.parse_args() if hasattr(module, 'parse_args') else module.build_arg_parser().parse_args([])
                    self.assertEqual(len(args.train_lock), 1)
                    self.assertEqual(len(args.test_lock), 1)
                    self.assertEqual(len(args.gen_decode_types), 1)
                    if hasattr(args, 'analysis'):
                        self.assertEqual(args.analysis, 'generalization')

    def test_real_epoch_reader_supports_three_forward_and_early_late_pairs(self):
        import utils
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            clean = root / 'clean' / 'sub79'
            clean.mkdir(parents=True)
            tables = []
            for session in (1, 2, 3, 4):
                data = self.data()
                block = data['beh_aligned'].copy()
                block['id'], block['id_sess'] = 79, f'79_{session}'
                block['block'], block['trial'] = 1, np.arange(1, 41)
                tables.append(block)
                for lock, prefix in (('s1', 'task1'), ('r1', 'response1'), ('s2', 'task2')):
                    ep = self.data(train_lock=lock, test_lock='s2')['train_epochs']
                    ep.metadata['trial_key'] = [f'sub79:sess{session}:rec:{i}' for i in range(40)]
                    ep.save(clean / f'clean_epochs_{prefix}_ICA_sub79_sess{session}-epo.fif', overwrite=True)
            behavior = root / 'behavior.txt'
            pd.concat(tables).to_csv(behavior, sep=';', index=False)
            configs = {lock: {**config, 'crop': (-.01, .01)} for lock, config in utils.CS.LOCK_CONFIGS.items()}
            with patch.object(utils.CS, 'LOCK_CONFIGS', configs):
                for train, test in (('s1', 'r1'), ('s1', 's2'), ('r1', 's2')):
                    for period, expected in (('all', 160), ('early', 80), ('late', 80)):
                        data = self.gen.load_subject('sub79', train, test, ('acc1', 'acc2'), period,
                                                     root / 'clean', behavior, root / 'missing_fit.txt')
                        self.assertEqual(len(data['train_epochs']), expected)
                        self.assertEqual(len(data['beh_aligned']), expected)
                        self.assertEqual(data['train_lock'], train)
                        self.assertEqual(data['test_lock'], test)
                        self.assertIsNone(data['w1'])

    def test_confidence_load_failure_does_not_block_accuracy_targets(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            data = self.data()
            def loader(*args, **kwargs):
                if 'w1' in args[3]:
                    raise FileNotFoundError('missing fit_par.txt')
                return data
            with patch.object(self.gen, 'load_subject', side_effect=loader), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    self.gen.run_selection('sub79', ('s1',), ('s2',), ('acc1', 'acc2', 'w1'),
                                           root / 'results', root / 'figures', n_splits=2,
                                           test_size=.25, estimator_kind='fixed_l2',
                                           fit_par_path=root / 'missing_fit.txt')
            for label, status in (('acc1', 'done'), ('acc2', 'done'), ('w1', 'error')):
                path = root / 'results/sub79' / self.gen.result_filename('sub79', 's1', 's2', label)
                with np.load(path) as saved:
                    self.assertEqual(saved['status'].item(), status)

    def test_reload_failure_invalidates_old_successful_results(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = self.export(root)
            with patch.object(self.gen, 'load_subject', side_effect=RuntimeError('bad trial alignment')):
                with self.assertRaises(RuntimeError):
                    self.gen.run_selection('sub79', ('s1',), ('s2',), ('acc1',), root / 'results', root / 'figures')
            with np.load(path) as saved:
                self.assertEqual(saved['status'].item(), 'error')
                self.assertIn('bad trial alignment', saved['message'].item())
            self.assertEqual(self.gen.load_group(root / 'results', 's1', 's2', 'acc1')['subjects'], [])

    def test_nested_model_and_r1_to_s2_direction_fit(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = self.gen.run_condition(self.data(train_lock='r1', test_lock='s2'), 'acc2',
                                          root / 'results', root / 'figures', n_splits=1,
                                          test_size=.25, estimator_kind='nested_l1')
            with np.load(path) as saved:
                self.gen.validate_result(saved, 'sub79', 'r1', 's2', 'acc2')

    def test_group_entrypoints_run_real_cluster_statistics_and_save_provenance(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for period in ('all', 'early'):
                for subject in ('sub79', 'sub80', 'sub81'):
                    self.export(root, subject, period=period)
            for filename, extra in (
                    ('28.0.group_cross_lock_generalization_cluster.py', []),
                    ('30.0.group_cross_lock_generalization_session_compare_cluster.py', ['--session-sets', 'early'])):
                group = load_script(filename)
                prefix = root / filename[:3]
                argv = ['group', '--train-lock', 's1', '--test-lock', 's2',
                        '--gen-decode-types', 'acc1', '--input-root', str(root / 'results'), *extra]
                with patch.object(group, 'RESULT_ROOT', prefix / 'results'), \
                        patch.object(group, 'FIGURE_ROOT', prefix / 'figures'), \
                        patch.object(group, 'N_PERMUTATIONS', 8), \
                        patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
                    summary = group.main()
                self.assertEqual(summary[0]['n_subjects'], 3)
                bundles = list((prefix / 'results').rglob('*.npz'))
                self.assertEqual(len(bundles), 1)
                with np.load(bundles[0]) as saved:
                    self.assertEqual(saved['train_lock'].item(), 's1')
                    self.assertEqual(saved['decode_type'].item(), 'acc1')
                    self.assertEqual(saved['cv_random_state'].item(), 17)
                    self.assertEqual(saved['estimator_kind'].item(), 'fixed_l2')
                    self.assertEqual(saved['data'].shape, (3, 3, 4))
                self.assertEqual(len(list((prefix / 'figures').rglob('*.png'))), 1)

    def test_28_and_30_savers_keep_legacy_w1_source_provenance(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for filename, period in (('28.0.group_cross_lock_generalization_cluster.py', 'all'),
                                     ('30.0.group_cross_lock_generalization_session_compare_cluster.py', 'early')):
                with self.subTest(filename=filename):
                    paths = [self.confidence_archive(root, 'sub79', 'abs1 < sub2.w1', period),
                             self.confidence_archive(root, 'sub80', 'abs1 >= sub2.w1', period)]
                    original = {path: path.read_bytes() for path in paths}
                    group = self.gen.load_group(root / 'results', 's1', 's2', 'w1', period)
                    entrypoint = load_script(filename)
                    out = root / filename[:3]
                    out.mkdir()
                    statistics = dict(T_obs=np.ones((3, 4)), clusters=[],
                                      cluster_p_values=np.array([]), H0=np.array([0.]))
                    with contextlib.redirect_stdout(io.StringIO()):
                        if period == 'all':
                            entrypoint.save_group_npz('w1', group, **statistics, out_dir=out)
                        else:
                            entrypoint.save_group_npz('w1', period, group, statistics, out)
                    with np.load(next(out.glob('*.npz')), allow_pickle=False) as saved:
                        self.assertEqual(saved['subjects'].tolist(), ['sub79', 'sub80'])
                        self.assertEqual(saved['label_definition'].item(), 'abs1 < sub2.w1 | abs1 >= sub2.w1')
                        self.assertEqual(saved['confidence_auc_partition'].item(), 'abs1 < sub2.w1 | abs1 >= sub2.w1')
                        self.assertEqual(saved['source_confidence_rules'].tolist(), ['abs1 < sub2.w1', 'abs1 >= sub2.w1'])
                        self.assertEqual(saved['source_confidence_polarities'].tolist(), ['legacy_low_lt', 'high_ge'])
                        self.assertEqual(saved['source_confidence_files'].tolist(), [str(path) for path in paths])
                        np.testing.assert_array_equal(saved['data'], group['data'])
                    for path, before in original.items():
                        self.assertEqual(path.read_bytes(), before)


def load_script_path(path):
    spec = importlib.util.spec_from_file_location('generated_matrix_' + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == '__main__':
    unittest.main()
