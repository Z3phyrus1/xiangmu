"""Synthetic, dataset-independent checks for paired R1 to S2 group inference."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit


FOLDER = Path(__file__).resolve().parents[1]
SCRIPT = FOLDER / '49.0.group_r1_s2_dot_line_cluster.py'
SCHEMA = 'r1-s2-dot-line-directional-full-window-v3'
CONDITION = 'r1_to_s2_w1_dot_line_generalization'


def write_status(root, subject, status, **extra):
    folder = Path(root) / subject
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (subject + '_' + CONDITION + '_status_discrete.json')
    path.write_text(json.dumps(dict(schema=SCHEMA, subject=subject, status=status,
                                   **extra)), encoding='utf-8')
    return path


class GroupCliTests(unittest.TestCase):
    def test_audit_distinguishes_legitimate_skips_from_missing_and_running(self):
        # Treating a running/missing job as a biological exclusion would hide
        # an incomplete cohort; this test requires separate persisted records.
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            write_status(root / 'input', 'sub21', 'skipped',
                         reason='insufficient classes for stratified split')
            write_status(root / 'input', 'sub22', 'running')
            result = subprocess.run([
                sys.executable, str(SCRIPT), '--project-root', str(root),
                '--input-root', str(root / 'input'),
                '--output-root', str(root / 'out'),
                '--figure-root', str(root / 'figures'),
                '--subjects', 'sub21', 'sub22', 'sub23'],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertTrue((root / 'out' / 'summary.json').is_file(),
                            result.stdout + result.stderr)
            summary = json.loads((root / 'out' / 'summary.json').read_text('utf-8'))
            self.assertEqual(summary['status'], 'insufficient_subjects')
            self.assertEqual(summary['n_subjects'], 0)
            self.assertEqual(summary['n_skipped'], 1)
            self.assertEqual(summary['n_rejected'], 2)
            with (root / 'out' / 'skipped_subjects.csv').open(
                    newline='', encoding='utf-8') as stream:
                self.assertEqual([row['subject'] for row in csv.DictReader(stream)],
                                 ['sub21'])
            with (root / 'out' / 'rejected_subjects.csv').open(
                    newline='', encoding='utf-8') as stream:
                self.assertEqual([row['subject'] for row in csv.DictReader(stream)],
                                 ['sub22', 'sub23'])
            self.assertEqual(list((root / 'out').glob('*.npz')), [])


def load_group():
    spec = importlib.util.spec_from_file_location('r1_s2_dot_line_group_test', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_archive(module, root, subject='sub901', primary=.52, **changes):
    """Hand-checked paired pools and repeat means, with the real core validator."""
    core = module.load_core()
    labels = np.tile([0, 1], 20)
    w1 = .5 + int(subject[3:]) / 10000.
    raw = np.empty((2, 2, 80, 72))
    raw[0, 0], raw[0, 1] = primary - .05, primary - .03
    raw[1, 0], raw[1, 1] = primary + .03, primary + .05
    payload = dict(
        schema=SCHEMA, subject=subject,
        meta_json=json.dumps(core.analysis_config(n_splits=2), sort_keys=True),
        direction_order=np.array(['dot_to_line', 'line_to_dot']),
        train_times=np.arange(-50, 30) / 100., test_times=np.arange(-42, 30) / 100.,
        trial_keys=np.array([subject + ':sess%d:record%d:%d' %
                             (i // 20 + 1, i // 20 + 1, i % 20) for i in range(40)]),
        sessions=np.repeat(['sess1', 'sess2'], 20), labels=labels,
        abs1=np.where(labels, w1, w1 - .1), w1=w1,
        source_domains=np.repeat(['dot', 'line'], 20),
        target_domains=np.repeat(['line', 'dot'], 20),
        ch_names=np.array(['Cz', 'Pz']), ch_types=np.array(['eeg', 'eeg']),
        channel_positions=np.zeros((2, 3)),
        r1_original_indices=np.arange(40), s2_original_indices=np.arange(40),
        scores_raw=raw, scores_direction_mean=raw.mean(axis=1),
        data_fingerprint=hashlib.sha256(subject.encode('ascii')).hexdigest())
    for direction, offset in [('dot_to_line', 0), ('line_to_dot', 20)]:
        pool = np.arange(20) + offset
        splits = list(StratifiedShuffleSplit(n_splits=2, test_size=.2,
                      random_state=12345).split(pool, labels[pool]))
        payload[direction + '_train_indices'] = np.array([pool[a] for a, b in splits])
        payload[direction + '_test_indices'] = np.array([pool[b] for a, b in splits])
    payload.update(changes)
    folder = Path(root) / subject
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / core.archive_name(subject)
    np.savez_compressed(path, **payload)
    write_status(root, subject, 'complete', archive_sha256=hashlib.sha256(
        path.read_bytes()).hexdigest())
    return path


class GroupArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_group()

    def test_directions_remain_separate_with_one_observation_per_person_per_direction(self):
        with tempfile.TemporaryDirectory() as root:
            for subject, mean in [('sub901', .52), ('sub902', .53), ('sub903', .54)]:
                write_archive(self.module, root, subject, mean)
            group = self.module.collect_subjects(root)
            self.assertEqual(group['subjects'], ['sub901', 'sub902', 'sub903'])
            self.assertEqual(group['direction_matrices'].shape, (3, 2, 80, 72))
            np.testing.assert_allclose(group['direction_matrices'][0, :, 0, 0], [.48, .56])
            np.testing.assert_allclose(group['direction_matrices'][:, 0, 0, 0], [.48, .49, .50])
            np.testing.assert_allclose(group['direction_matrices'][:, 1, 0, 0], [.56, .57, .58])
            self.assertNotIn('matrices', group)
            self.assertEqual(group['rejected'], [])

    def test_missing_direction_hash_mismatch_and_corrupt_zip_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = write_archive(self.module, root, 'sub901')
            path.write_bytes(path.read_bytes() + b'tamper')
            write_archive(self.module, root, 'sub902',
                          direction_order=np.array(['dot_to_line']))
            path = write_archive(self.module, root, 'sub903')
            path.write_bytes(b'PK\x03\x04corrupt zip')
            write_status(root, 'sub903', 'complete', archive_sha256=hashlib.sha256(
                path.read_bytes()).hexdigest())
            group = self.module.collect_subjects(root)
            self.assertEqual(group['subjects'], [])
            self.assertEqual([row['subject'] for row in group['rejected']],
                             ['sub901', 'sub902', 'sub903'])
            self.assertEqual(group['skipped'], [])

    def test_configuration_axes_names_and_channel_types_must_match(self):
        with tempfile.TemporaryDirectory() as root:
            write_archive(self.module, root, 'sub901')
            core = self.module.load_core()
            write_archive(self.module, root, 'sub902', meta_json=json.dumps(
                core.analysis_config(n_splits=2, c_value=2.)))
            write_archive(self.module, root, 'sub903',
                          test_times=np.arange(-42, 30) / 100. + 1e-10)
            write_archive(self.module, root, 'sub904', ch_names=np.array(['Pz', 'Cz']))
            write_archive(self.module, root, 'sub905', ch_types=np.array(['eeg', 'eog']))
            group = self.module.collect_subjects(root)
            self.assertEqual(group['subjects'], ['sub901'])
            self.assertEqual(len(group['rejected']), 4)

    def test_rerun_that_changes_status_during_validation_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            write_archive(self.module, root)
            original = self.module._sha256
            def hash_during_rerun(path):
                write_status(root, 'sub901', 'running')
                return original(path)
            with patch.object(self.module, '_sha256', side_effect=hash_during_rerun):
                group = self.module.collect_subjects(root)
            self.assertEqual(group['subjects'], [])
            self.assertEqual(len(group['rejected']), 1)

    def test_explicit_cohort_preserves_absent_subject_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            write_archive(self.module, root / 'input')
            cohort = root / 'cohort.json'
            cohort.write_text(json.dumps({'subjects': ['sub902', 'sub901']}), 'utf-8')
            group = self.module.collect_subjects(root / 'input', cohort=cohort)
            self.assertEqual(group['requested'], ['sub901', 'sub902'])
            self.assertEqual(group['subjects'], ['sub901'])
            self.assertEqual(group['rejected'][0]['subject'], 'sub902')
            with self.assertRaises(ValueError):
                self.module.collect_subjects(root / 'input', subjects=['sub901', 'sub901'])

    def test_real_cli_saves_numeric_subject_inference_and_invalidates_old_outputs(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            inputs = root / 'results' / 'decoding_r1_s2_dot_line_discrete'
            for number, mean in [(901, .51), (902, .52), (903, .53), (904, .54), (905, .55)]:
                write_archive(self.module, inputs, 'sub' + str(number), mean)
            command = [sys.executable, str(SCRIPT), '--project-root', str(root),
                       '--n-permutations', '32', '--n-jobs', '1']
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            output = root / 'results' / 'group_r1_s2_dot_line_discrete'
            figures = root / 'figures' / 'group_r1_s2_dot_line_discrete'
            summary = json.loads((output / 'summary.json').read_text('utf-8'))
            self.assertEqual(summary['n_subjects'], 5)
            self.assertEqual(summary['n_primary_tests'], 2)
            self.assertTrue(summary['directional_inference'])
            self.assertFalse(summary['bidirectional_average'])
            self.assertEqual(summary['status'], 'complete')
            archives = list(output.glob('*.npz'))
            self.assertEqual(len(archives), 1)
            with np.load(archives[0], allow_pickle=False) as saved:
                for key in saved.files:
                    self.assertNotEqual(saved[key].dtype.kind, 'O')
                self.assertEqual(saved['statistical_unit'].item(), 'subject')
                self.assertEqual(saved['direction_subject_matrices'].shape, (5, 2, 80, 72))
                np.testing.assert_allclose(saved['direction_subject_matrices'][:, 0, 0, 0],
                                           [.47, .48, .49, .50, .51])
                np.testing.assert_allclose(saved['direction_t_obs'][:, 0, 0],
                                           [-np.sqrt(2), 7 * np.sqrt(2)])
                np.testing.assert_allclose(saved['direction_group_means'][:, 0, 0], [.49, .57])
                self.assertFalse(any(key.startswith('primary_') for key in saved.files))
                self.assertEqual(saved['direction_significant_masks'].shape, (2, 80, 72))
                for direction in self.module.DIRECTIONS:
                    self.assertEqual(saved[direction + '_cluster_masks'].shape[1:], (80, 72))
                    np.testing.assert_allclose(saved[direction + '_cluster_p_values'],
                        np.minimum(1., 2 * saved[direction + '_cluster_p_values_within_direction']))
            self.assertTrue((output / 'clusters.csv').is_file())
            self.assertEqual(len(list(figures.glob('*.png'))), 1)
            self.assertEqual(len(list(figures.glob('*.pdf'))), 1)
            for number in range(901, 906):
                write_status(inputs, 'sub' + str(number), 'running')
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True)
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertEqual(list(output.glob('*.npz')), [])
            self.assertFalse((output / 'clusters.csv').exists())
            self.assertEqual(list(figures.glob('*.png')), [])
            self.assertEqual(list(figures.glob('*.pdf')), [])


class GroupPlotTests(unittest.TestCase):
    def test_two_panels_preserve_separate_directions_and_each_significance_outline(self):
        # A transpose, direction-specific cluster overlay or independent color
        # limits could make the two directions appear spuriously different.
        module = load_group()
        self.assertTrue(hasattr(module, 'plot_group'), 'Missing three-panel plot')
        group = dict(train_times=np.array([-.5, -.1, .2]),
                     test_times=np.array([-.42, .2]),
                     direction_matrices=np.array([
                         [[[.45, .46], [.47, .48], [.49, .50]],
                          [[.50, .51], [.52, .53], [.54, .55]]],
                         [[[.47, .48], [.49, .50], [.51, .52]],
                          [[.48, .49], [.50, .51], [.52, .53]]]]))
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        figure = module.plot_group(group, np.ones((2, 3, 2), dtype=bool))
        try:
            axes = figure.axes[:2]
            self.assertEqual(len(figure.axes), 3)
            np.testing.assert_allclose(axes[0].collections[0].get_array().ravel(),
                                       [.46, .47, .48, .49, .50, .51])
            np.testing.assert_allclose(axes[1].collections[0].get_array().ravel(),
                                       [.49, .50, .51, .52, .53, .54])
            for axis in axes:
                self.assertEqual(axis.get_xlabel(), 'Time to stimulus (s)')
                self.assertEqual(axis.get_ylabel(), 'Time to response (s)')
                self.assertEqual(axis.get_xlim(), (-.42, .3))
                self.assertEqual(axis.get_ylim(), (-.5, .3))
                self.assertEqual(axis.collections[0].get_clim(), (.45, .55))
                self.assertAlmostEqual(axis.collections[0].norm(.5), .5)
                self.assertFalse(axis.spines['top'].get_visible())
                self.assertFalse(axis.spines['right'].get_visible())
                self.assertFalse(any(line.get_visible()
                                     for line in axis.get_xgridlines() + axis.get_ygridlines()))
                coordinates = axis.collections[0].get_coordinates()
                self.assertEqual(coordinates[0, 0, 0], -.42)
                self.assertEqual(coordinates[-1, -1, 0], .3)
                self.assertEqual(coordinates[0, 0, 1], -.5)
                self.assertEqual(coordinates[-1, -1, 1], .3)
            for axis in axes:
                outlines = [item for item in axis.collections if isinstance(item, LineCollection)]
                self.assertEqual(len(outlines), 1)
                self.assertGreaterEqual(len(outlines[0].get_segments()), 4)
            self.assertEqual(figure.axes[2].get_ylabel(), 'ROC AUC')
            self.assertTrue(any('both directions' in text.get_text().lower()
                                for text in figure.texts))
        finally:
            plt.close(figure)


if __name__ == '__main__':
    unittest.main()
