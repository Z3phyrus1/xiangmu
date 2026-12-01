"""Conditional target-label inference and strict LOSO fold collection."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
CATEGORY = ROOT.name.replace('3.decoding_', '')


def load_group():
    spec = importlib.util.spec_from_file_location('loso_group_' + CATEGORY,
        ROOT / '45.0.group_dot_line_loso.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fold(y, scores, sessions=None):
    return dict(target_y=np.asarray(y), target_decision=np.asarray(scores, float),
        target_sessions=np.asarray(sessions if sessions is not None else ['s1'] * len(y)))


class ConditionalPermutationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_group()

    def test_rank_auc_matches_sklearn_with_ties_and_batched_labels(self):
        margins = np.array([[1, 0], [1, 2], [0, 2], [3, 1], [2, 1], [0, 0.]])
        labels = np.array([[0, 1, 0, 1, 1, 0], [1, 0, 1, 0, 1, 0]])
        actual = self.m.auc_from_ranks(rankdata(margins, axis=0), labels)
        expected = [[roc_auc_score(y, margins[:, t]) for t in range(2)] for y in labels]
        np.testing.assert_allclose(actual, expected)
        np.testing.assert_allclose(self.m.auc_from_ranks(rankdata(margins, axis=0), labels[0]),
                                   expected[0])

    def test_permutations_preserve_session_counts_and_are_synchronous_over_time(self):
        y = np.tile([0, 0, 1, 1, 1, 0], 2)
        sessions = np.repeat(['s1', 's2'], 6)
        rng = np.random.RandomState(9)
        margins = np.column_stack([np.arange(12), np.arange(12), -np.arange(12)])
        ranks = rankdata(margins, axis=0)
        for _ in range(20):
            permuted = self.m.permute_within_sessions(y, sessions, rng)
            for session in np.unique(sessions):
                np.testing.assert_array_equal(np.sort(permuted[sessions == session]),
                                              np.sort(y[sessions == session]))
            scores = self.m.auc_from_ranks(ranks, permuted)
            self.assertAlmostEqual(scores[0], scores[1])
            self.assertAlmostEqual(scores[0] + scores[2], 1.)

    def test_equal_person_mean_is_not_pooled_trial_auc(self):
        small = fold([0, 1], [[0, 0], [1, 1]])
        large = fold([0, 1] * 20, np.tile([[1, 1], [0, 0]], (20, 1)))
        result = self.m.conditional_cluster_test([small, large], n_permutations=31)
        np.testing.assert_allclose(result['mean_auc'], [.5, .5])
        self.assertFalse(result['significant_mask'].any())
        pooled = roc_auc_score(np.r_[small['target_y'], large['target_y']],
                               np.r_[small['target_decision'][:, 0], large['target_decision'][:, 0]])
        self.assertNotAlmostEqual(pooled, result['mean_auc'][0])

    def test_zero_effect_has_no_clusters_and_signal_uses_empirical_max_null(self):
        y = np.tile([0, 1], 10)
        null = [fold(y, np.ones((20, 6))) for _ in range(4)]
        result = self.m.conditional_cluster_test(null, n_permutations=31, seed=4)
        np.testing.assert_array_equal(result['t_observed'], np.zeros(6))
        self.assertEqual(len(result['cluster_masses']), 0)
        np.testing.assert_array_equal(result['null_max_cluster_mass'], np.zeros(31))
        signal = []
        for i in range(5):
            margins = np.zeros((20, 6))
            margins[:, 1:5] = y[:, None] + np.random.RandomState(i).normal(0, .03, (20, 4))
            signal.append(fold(y, margins))
        result = self.m.conditional_cluster_test(signal, n_permutations=63, seed=4)
        np.testing.assert_array_equal(result['significant_mask'], [False, True, True, True, True, False])
        expected = [(1 + np.count_nonzero(result['null_max_cluster_mass'] >= mass)) / 64.
                    for mass in result['cluster_masses']]
        np.testing.assert_allclose(result['cluster_p_values'], expected)
        again = self.m.conditional_cluster_test(signal, n_permutations=63, seed=4)
        np.testing.assert_array_equal(result['null_max_cluster_mass'], again['null_max_cluster_mass'])

    def test_cluster_forming_rule_and_time_adjacency(self):
        clusters = self.m.positive_clusters(np.array([0., 3., 4., -8., 3.]), 2.)
        self.assertEqual(clusters, [(1, 3, 7.), (4, 5, 3.)])
        from scipy.stats import t
        y = np.tile([0, 1], 5)
        result = self.m.conditional_cluster_test([fold(y, np.ones((10, 2))) for _ in range(3)],
                                                n_permutations=31)
        self.assertAlmostEqual(result['cluster_threshold'], t.ppf(.95, 2))
        for invalid in (0, -1, True):
            with self.assertRaises(ValueError):
                self.m.conditional_cluster_test([fold(y, np.ones((10, 2)))] * 3,
                                                n_permutations=invalid)

    def test_permutation_statistic_matches_independent_sklearn_reference(self):
        y = np.array([0, 1, 0, 1, 1, 0])
        sessions = np.repeat(['s1', 's2'], 3)
        folds = [fold(y, np.random.RandomState(i).normal(size=(6, 4)), sessions) for i in range(3)]
        actual = self.m.conditional_cluster_test(folds, n_permutations=31, seed=14)
        rng = np.random.RandomState(14)
        reference = np.empty((31, 3, 4))
        for person, data in enumerate(folds):
            for permutation in range(31):
                shuffled = y.copy()
                for session in ('s1', 's2'):
                    indices = np.flatnonzero(sessions == session)
                    shuffled[indices] = rng.permutation(y[indices])
                # With untied margins, the exact AUC denominator is n0*n1.
                # Remove trapezoidal-roundoff before checking zero-variance t.
                pairs = shuffled.sum() * (len(shuffled) - shuffled.sum())
                reference[permutation, person] = [np.rint(roc_auc_score(shuffled,
                    data['target_decision'][:, time]) * pairs) / pairs for time in range(4)]
        centered = reference - .5
        mean = centered.mean(axis=1)
        se = centered.std(axis=1, ddof=1) / np.sqrt(3)
        with np.errstate(divide='ignore', invalid='ignore'):
            statistic = mean / se
        statistic[(mean == 0) & (se == 0)] = 0
        maxima = []
        for values in statistic:
            running, maximum = 0., 0.
            for value in values:
                running = running + value if value > actual['cluster_threshold'] else 0.
                maximum = max(maximum, running)
            maxima.append(maximum)
        np.testing.assert_allclose(actual['null_max_cluster_mass'], maxima)


class FoldCollectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_group()
        cls.core = cls.m.load_core()

    def fixture(self, root, skipped=False):
        core = self.core
        path = core.cohort_path(root, 's1')
        times = np.array([-.01, 0., .01])
        records = {}
        for i in range(4):
            s = 'sub' + str(i + 1)
            y = np.tile([0, 1], 10)
            if skipped and i == 0:
                y[10:] = 0
            records[s] = dict(X=np.random.RandomState(i).normal(size=(20, 2, 3)), y=y,
                domains=np.repeat(['dot', 'line'], 10), sessions=np.tile(np.repeat(['sess1', 'sess2'], 5), 2),
                trial_keys=np.asarray([s + ':trial:' + str(j) for j in range(20)]),
                times=times, ch_names=np.array(['Cz', 'Pz']), abs1=y.astype(float), w1=.5,
                subject=s, schema=core.INPUT_SCHEMA, category=CATEGORY, lock='s1', decode_type='w1',
                preprocessing_json=core._json(core.preprocessing_config('s1')))
        manifest = dict(schema=core.COHORT_SCHEMA, category=CATEGORY, lock='s1', load_data='s1',
            decode_type='w1', subjects=list(records), times=times.tolist(), ch_names=['Cz', 'Pz'],
            preprocessing=core.preprocessing_config('s1'), model_config=core.model_config(), subject_files={})
        for s, record in records.items():
            fingerprint = core.input_fingerprint(record)
            record['input_fingerprint'] = fingerprint
            cache = path.parent / (s + '.npz')
            core._atomic(cache, record, npz=True)
            manifest['subject_files'][s] = dict(file=cache.name, sha256=core._sha256(cache),
                                               input_fingerprint=fingerprint)
        manifest['cohort_id'] = core._cohort_id(manifest)
        core._atomic(path, manifest)
        for s in records:
            args = core.build_arg_parser().parse_args(['--subject', s, '--cohort-file', str(path),
                                                       '--project-root', str(root), '--n-jobs', '1'])
            core.run_subject(args)
        return manifest

    def test_collection_includes_equal_people_and_audits_legitimate_skips_without_loading_x(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.fixture(tmp, skipped=True)
            original_getitem = np.lib.npyio.NpzFile.__getitem__
            def metadata_only(bundle, key):
                if key == 'X':
                    raise AssertionError('group must not decompress X')
                return original_getitem(bundle, key)
            with patch.object(self.core, 'load_cohort_records', side_effect=AssertionError('must not load X')), \
                    patch.object(np.lib.npyio.NpzFile, '__getitem__', metadata_only):
                result = self.m.collect_folds(tmp, 's1', 'dot_to_line', core=self.core)
            self.assertEqual(result['included_subjects'], ['sub2', 'sub3', 'sub4'])
            self.assertEqual(result['skipped_subjects'], ['sub1'])
            self.assertIn('single-class', result['audit_rows'][0]['reason'])

    def test_failed_rerun_status_rejects_preserved_old_success_npz(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.fixture(tmp)
            path = self.core.fold_path(tmp, 'sub1', 's1', 'dot_to_line')
            status = path.with_name(path.stem.replace('_scores_', '_status_') + '.json')
            state = json.loads(status.read_text(encoding='utf-8'))
            state.update(status='failed', reason='a rerun failed')
            status.write_text(json.dumps(state), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'status'):
                self.m.collect_folds(tmp, 's1', 'dot_to_line', core=self.core)

    def test_missing_fold_or_status_and_cohort_mismatch_are_errors(self):
        for damage in ('missing_fold', 'missing_status', 'status_cohort', 'cohort', 'target_score', 'train_audit'):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as tmp:
                self.fixture(tmp)
                path = self.core.fold_path(tmp, 'sub1', 's1', 'dot_to_line')
                status = path.with_name(path.stem.replace('_scores_', '_status_') + '.json')
                if damage == 'missing_fold':
                    path.unlink()
                elif damage == 'missing_status':
                    status.unlink()
                elif damage == 'status_cohort':
                    state = json.loads(status.read_text(encoding='utf-8'))
                    state['cohort_id'] = 'wrong'
                    status.write_text(json.dumps(state), encoding='utf-8')
                else:
                    with np.load(path, allow_pickle=False) as saved:
                        payload = {key: saved[key] for key in saved.files}
                    if damage == 'cohort':
                        payload['cohort_id'] = 'wrong'
                    elif damage == 'target_score':
                        payload['scores_test_mean'] = np.zeros(3)
                    else:
                        payload['train_trial_keys'] = payload['train_trial_keys'][:-1]
                    self.core._atomic(path, payload, npz=True)
                expected = {'missing_fold': 'Missing frozen', 'missing_status': 'Missing frozen',
                    'status_cohort': 'status/cohort', 'cohort': 'metadata mismatch',
                    'target_score': 'AUC disagrees', 'train_audit': 'train_trial_keys'}[damage]
                with self.assertRaisesRegex((ValueError, FileNotFoundError), expected):
                    self.m.collect_folds(tmp, 's1', 'dot_to_line', core=self.core)

    def test_cli_outputs_include_audits_null_cluster_data_and_png_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = self.fixture(tmp, skipped=True)
            outputs = self.m.main(['--project-root', tmp, '--load-data', 's1', '--direction',
                                   'dot_to_line', '--n-permutations', '31', '--seed', '5'])
            output = outputs[0]
            for name in ('group.npz', 'metadata.json', 'fold_audit.csv', 'included.csv',
                         'skipped.csv', 'clusters.csv', 'timepoint.csv'):
                self.assertTrue((output / name).is_file(), name)
            with np.load(output / 'group.npz', allow_pickle=False) as saved:
                self.assertEqual(saved['scores'].shape, (3, 3))
                self.assertEqual(saved['null_max_cluster_mass'].shape, (31,))
                metadata = json.loads(saved['metadata_json'].item())
                self.assertEqual(metadata['cohort_id'], manifest['cohort_id'])
                self.assertFalse(metadata['category_difference_inference'])
                self.assertEqual(metadata['averaging'], 'equal_person_auc')
            figure_dir = Path(tmp) / 'figures/group_sliding_category_comparison'
            for suffix in ('png', 'pdf'):
                images = list(figure_dir.glob('group_dot_line_loso_' + CATEGORY + '__*.' + suffix))
                self.assertEqual(len(images), 1)
                self.assertGreater(images[0].stat().st_size, 1000)


if __name__ == '__main__':
    unittest.main()
