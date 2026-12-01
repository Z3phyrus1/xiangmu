"""Scientific invariants for within-subject cross-lock dot/line decoding."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

FOLDER = Path(__file__).resolve().parents[1]
SCRIPT = FOLDER / '48.0.single_subject_r1_s2_dot_line.py'


def load_core():
    spec = importlib.util.spec_from_file_location('r1_s2_core_test', str(SCRIPT))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def numeric_data():
    rng = np.random.RandomState(17)
    y = np.tile([0, 1], 20)
    domains = np.repeat(['dot', 'line'], 20)
    x = rng.normal(size=(40, 3, 3))
    z = rng.normal(size=(40, 3, 2))
    x[:, 0, :] += y[:, None] * .7
    z[:, 0, :] += y[:, None] * .7
    return dict(X_train=x, X_test=z, labels=y,
                source_domains=domains, target_domains=np.where(domains == 'dot', 'line', 'dot'),
                trial_keys=np.array(['sub901:sess%d:rec:%d' % (i // 20 + 1, i % 20) for i in range(40)]),
                train_times=np.array([-.5, -.49, -.48]), test_times=np.array([0., .01]))


def archive_fixture(subject='sub901'):
    core, data = load_core(), numeric_data()
    data.update(train_times=np.arange(-50, 30) / 100., test_times=np.arange(-42, 30) / 100.,
                abs1=np.where(data['labels'], .5, .25), w1=.5,
                ch_names=np.array(['Fz', 'Cz', 'Pz']), ch_types=np.repeat('eeg', 3),
                channel_positions=np.zeros((3, 3)), sessions=np.repeat(['sess1', 'sess2'], 20),
                r1_original_indices=np.arange(40), s2_original_indices=np.arange(40))
    data['trial_keys'] = np.char.replace(data['trial_keys'], 'sub901', subject)
    data['X_train'] = np.repeat(data['X_train'][:, :, :1], 80, axis=2)
    data['X_test'] = np.repeat(data['X_test'][:, :, :1], 72, axis=2)
    raw = np.random.RandomState(int(subject[3:])).uniform(.45, .65, (2, 3, 80, 72))
    result = dict(scores_raw=raw, scores_direction_mean=raw.mean(axis=1))
    for direction in core.DIRECTIONS:
        pool = np.flatnonzero(data['source_domains'] == direction.split('_to_')[0])
        splits = list(StratifiedShuffleSplit(n_splits=3, test_size=.2, random_state=12345).split(
            pool, data['labels'][pool]))
        result[direction + '_train_indices'] = np.array([pool[a] for a, b in splits])
        result[direction + '_test_indices'] = np.array([pool[b] for a, b in splits])
    return core.make_payload(subject, data, result, core.analysis_config(n_splits=3))


class CoreTests(unittest.TestCase):
    def test_script_exists(self):
        self.assertTrue(SCRIPT.is_file(), 'New cross-lock decoder is not implemented')

    def test_full_s2_window_includes_negative_times_without_an_overlap_mask(self):
        core, data = load_core(), numeric_data()
        self.assertEqual(core.TRAIN_WINDOW, (-.5, .3))
        self.assertEqual(core.TEST_WINDOW, (-.42, .3))
        self.assertEqual(core.analysis_config()['physical_time_overlap_policy'],
                         'keep_all_train_test_time_cells')
        data['test_times'] = np.arange(-42, 30) / 100.
        data['X_test'] = np.random.RandomState(811).normal(size=(40, 3, 72))
        result = core.fit_bidirectional(data, n_splits=2, n_jobs=1)
        self.assertEqual(result['scores_raw'].shape, (2, 2, 3, 72))
        self.assertTrue(np.isfinite(result['scores_raw']).all())
        train, test = result['dot_to_line_train_indices'][0], result['dot_to_line_test_indices'][0]
        clf = core.helper.utils.make_fixed_logreg_classifier(random_state=12345, c_value=1., max_iter=3000)
        clf.fit(data['X_train'][train, :, 1], data['labels'][train])
        for time in (0, 41, 42, 71):
            expected = roc_auc_score(data['labels'][test],
                clf.decision_function(data['X_test'][test, :, time]))
            self.assertAlmostEqual(result['scores_raw'][0, 0, 1, time], expected, places=13)

    @unittest.skipUnless(SCRIPT.is_file(), 'decoder missing')
    def test_threshold_equality_is_high(self):
        core = load_core()
        np.testing.assert_array_equal(core.confidence_labels([.49, .5, .51], .5), [0, 1, 1])

    @unittest.skipUnless(SCRIPT.is_file(), 'decoder missing')
    def test_no_reused_trials_and_exact_auc_average(self):
        core, data = load_core(), numeric_data()
        result = core.fit_bidirectional(data, n_splits=3, n_jobs=1)
        self.assertEqual(result['scores_raw'].shape, (2, 3, 3, 2))
        for direction in core.DIRECTIONS:
            train = result[direction + '_train_indices']
            test = result[direction + '_test_indices']
            self.assertEqual(train.shape, (3, 16))
            self.assertEqual(test.shape, (3, 4))
            for a, b in zip(train, test):
                self.assertFalse(set(data['trial_keys'][a]) & set(data['trial_keys'][b]))
                self.assertEqual(set(data['labels'][a]), {0, 1})
                self.assertEqual(set(data['labels'][b]), {0, 1})
        np.testing.assert_allclose(result['scores_direction_mean'], result['scores_raw'].mean(axis=1))
        self.assertNotIn('scores_mean', result, 'The two transfer directions must not be averaged')
        self.assertEqual(core.analysis_config()['aggregation'], 'repeat_mean_within_each_direction_no_direction_average')
        train, test = result['dot_to_line_train_indices'][0], result['dot_to_line_test_indices'][0]
        clf = core.helper.utils.make_fixed_logreg_classifier(random_state=12345, c_value=1., max_iter=3000)
        clf.fit(data['X_train'][train, :, 1], data['labels'][train])
        expected = roc_auc_score(data['labels'][test], clf.decision_function(data['X_test'][test, :, 0]))
        self.assertAlmostEqual(result['scores_raw'][0, 0, 1, 0], expected, places=13)

    @unittest.skipUnless(SCRIPT.is_file(), 'decoder missing')
    def test_one_direction_failure_has_no_average(self):
        core, data = load_core(), numeric_data()
        data['labels'][20:] = 1
        with self.assertRaises(core.InsufficientTrials):
            core.fit_bidirectional(data, n_splits=2, n_jobs=1)

    @unittest.skipUnless(SCRIPT.is_file(), 'decoder missing')
    def test_same_domain_or_duplicate_identity_rejected(self):
        core, data = load_core(), numeric_data()
        data['target_domains'] = data['source_domains'].copy()
        with self.assertRaises(ValueError):
            core.fit_bidirectional(data, n_splits=2, n_jobs=1)
        data = numeric_data()
        data['trial_keys'][1] = data['trial_keys'][0]
        with self.assertRaises(ValueError):
            core.fit_bidirectional(data, n_splits=2, n_jobs=1)

    @unittest.skipUnless(SCRIPT.is_file(), 'decoder missing')
    def test_window_is_stop_exclusive_and_requires_coverage(self):
        core = load_core()
        times = np.arange(-50, 31) / 100.
        indices = core.window_indices(times, (-.5, .3))
        self.assertEqual(len(indices), 80)
        self.assertAlmostEqual(times[indices[-1]], .29)
        self.assertEqual(len(core.window_indices(times, (0., .3))), 30)
        with self.assertRaises(ValueError):
            core.window_indices(times[:-2], (0., .3))

    @unittest.skipUnless(SCRIPT.is_file(), 'decoder missing')
    def test_archive_requires_exact_time_axis_not_just_coverage(self):
        core, bundle = load_core(), archive_fixture()
        core.validate_archive(bundle, 'sub901')
        bundle['test_times'] = np.r_[bundle['test_times'], .3]
        bundle['scores_raw'] = np.concatenate([bundle['scores_raw'], bundle['scores_raw'][:, :, :, -1:]], axis=3)
        bundle['scores_direction_mean'] = bundle['scores_raw'].mean(axis=1)
        with self.assertRaises(ValueError):
            core.validate_archive(bundle, 'sub901')

    @unittest.skipUnless(SCRIPT.is_file(), 'decoder missing')
    def test_archive_rejects_label_average_and_trial_leakage_corruption(self):
        core = load_core()
        for field in ('labels', 'scores_direction_mean', 'dot_to_line_test_indices'):
            bundle = archive_fixture()
            if field == 'labels':
                bundle[field] = 1 - bundle[field]
            elif field == 'scores_direction_mean':
                bundle[field] = bundle[field] + .01
            else:
                bundle[field][0, 0] = bundle['dot_to_line_train_indices'][0, 0]
            with self.subTest(field=field), self.assertRaises(ValueError):
                core.validate_archive(bundle)

    def test_old_poststimulus_only_archive_is_not_accepted_as_a_full_matrix(self):
        core, bundle = load_core(), archive_fixture()
        selected = bundle['test_times'] >= 0
        bundle['test_times'] = bundle['test_times'][selected]
        bundle['scores_raw'] = bundle['scores_raw'][:, :, :, selected]
        bundle['scores_direction_mean'] = bundle['scores_raw'].mean(axis=1)
        with self.assertRaises(ValueError):
            core.validate_archive(bundle)
        bundle['schema'] = 'r1-s2-dot-line-within-v1'
        with self.assertRaises(ValueError):
            core.validate_archive(bundle)


if __name__ == '__main__':
    unittest.main()
