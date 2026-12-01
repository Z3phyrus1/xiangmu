"""Synthetic files only: the subject, not a CV repeat, is the group unit."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_module():
    spec = importlib.util.spec_from_file_location(
        'dot_line_group_test', ROOT / '25.0.group_dot_line_cross_decoding_cluster.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def payload(subject='sub18', level=.6):
    raw = np.array([[level, level+.02, level-.01],
                    [level+.02, level, level+.01]])
    return dict(analysis_kind='dot_line_cross_decoding', schema_version=1,
                sub=subject, load_data='s1', decode_type='acc1',
                direction='dot_to_line', decode_method='sliding', task_stage='task1',
                scores_test_raw=raw, scores_test_mean=raw.mean(axis=0),
                scores_validation_raw=raw-.05,
                scores_validation_mean=(raw-.05).mean(axis=0),
                times=np.array([-.01, 0., .01]), n_splits=2, test_size=.2,
                random_state=12345, n_jobs=1, logreg_c=1., penalty='l1',
                solver='liblinear', class_weight='balanced', max_iter=3000,
                preprocessing_schema='s1-common-mean-v2', baseline=[-1.2, 0.],
                crop=[-.5, .3], resample_hz=100., label_rule='acc1', w1=np.nan,
                ch_names=['Cz', 'Pz'], source_sessions=['sess1'],
                target_sessions=['sess2'],
                train_indices=[list(range(8)), list(range(2, 10))],
                validation_indices=[[8, 9], [0, 1]], test_indices=[10, 11, 12, 13],
                y=[0, 1]*7)


def write_subject(root, values):
    subject = values['sub']
    folder = Path(root) / subject
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{subject}_s1_acc1_dot_to_line_sliding_scores.npz'
    np.savez_compressed(path, **values)
    return path


class DotLineGroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_module()

    def test_one_curve_per_subject_averages_repeats_before_group(self):
        with tempfile.TemporaryDirectory() as name:
            write_subject(name, payload('sub18', .6))
            write_subject(name, payload('sub19', .7))
            data = self.module.collect_condition(name, 's1', 'acc1', 'dot_to_line')
            self.assertEqual(data['test_curves'].shape, (2, 3))
            np.testing.assert_allclose(data['test_curves'],
                                       [[.61, .61, .6], [.71, .71, .7]])
            self.assertEqual(data['subjects'], ['sub18', 'sub19'])

    def test_invalid_arrays_identity_and_audit_are_rejected(self):
        changes = [dict(sub='sub99'), dict(times=[0., -.01, .01]),
                   dict(scores_test_mean=[.1, .1, .1]),
                   dict(scores_test_raw=[[1.1, .5, .5], [.6, .6, .6]]),
                   dict(scores_test_raw=[[np.nan, .5, .5], [.6, .6, .6]]),
                   dict(direction='line_to_dot'),
                   dict(train_indices=[[0, 10], [1, 2]])]
        with tempfile.TemporaryDirectory() as name:
            path = write_subject(name, payload())
            for change in changes:
                with self.subTest(change=change):
                    np.savez_compressed(path, **{**payload(), **change})
                    with self.assertRaises(ValueError):
                        self.module.load_subject(path, 'sub18', 's1', 'acc1', 'dot_to_line')

    def test_mixed_configuration_is_rejected_and_missing_is_skipped(self):
        with tempfile.TemporaryDirectory() as name:
            write_subject(name, payload('sub18'))
            write_subject(name, {**payload('sub19'), 'logreg_c': 2.})
            (Path(name) / 'sub20').mkdir()
            data = self.module.collect_condition(name, 's1', 'acc1', 'dot_to_line')
            self.assertEqual(data['subjects'], ['sub18'])
            self.assertEqual(data['rejected'][0]['subject'], 'sub19')
            self.assertIn('logreg_c', data['rejected'][0]['reason'])
            self.assertEqual(data['skipped'][0]['subject'], 'sub20')

    def test_skipped_status_excludes_old_scores(self):
        with tempfile.TemporaryDirectory() as name:
            path = write_subject(name, payload())
            status = path.with_name(path.name.replace('_scores.npz', '_status.json'))
            status.write_text(json.dumps(dict(status='skipped', reason='one class',
                                              sub='sub18', load_data='s1',
                                              decode_type='acc1', direction='dot_to_line')),
                              encoding='utf-8')
            data = self.module.collect_condition(name, 's1', 'acc1', 'dot_to_line')
            self.assertEqual(data['subjects'], [])
            self.assertEqual(data['skipped'][0]['reason'], 'one class')

    def test_subject_specific_threshold_and_execution_jobs_may_differ(self):
        with tempfile.TemporaryDirectory() as name:
            for subject, threshold, jobs in [('sub18', .7, 1), ('sub19', 1.2, 4)]:
                p = {**payload(subject), 'decode_type': 'w1', 'w1': threshold,
                     'label_rule': 'abs1 < subject_w1', 'n_jobs': jobs}
                folder = Path(name) / subject
                folder.mkdir()
                np.savez_compressed(folder / f'{subject}_s1_w1_dot_to_line_sliding_scores.npz', **p)
            data = self.module.collect_condition(name, 's1', 'w1', 'dot_to_line')
            self.assertEqual(data['subjects'], ['sub18', 'sub19'])

    def test_confidence_auc_accepts_both_polarities_and_preserves_sources(self):
        with tempfile.TemporaryDirectory() as name:
            for subject, rule in [('sub18', 'abs1 < subject_w1'), ('sub19', 'abs1 >= subject_w1')]:
                values = {**payload(subject), 'decode_type': 'w1', 'w1': 1., 'label_rule': rule}
                folder = Path(name) / subject
                folder.mkdir()
                np.savez_compressed(folder / f'{subject}_s1_w1_dot_to_line_sliding_scores.npz', **values)
            data = self.module.collect_condition(name, 's1', 'w1', 'dot_to_line')
            self.assertEqual(data['subjects'], ['sub18', 'sub19'])
            self.assertEqual([row['source_label_rule'] for row in data['included']],
                             ['abs1 < subject_w1', 'abs1 >= subject_w1'])

    def test_insufficient_cohort_invalidates_previous_group_outputs(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            write_subject(root / 'input', payload())
            condition = 's1_acc1_dot_to_line_sliding'
            out = root / 'results' / condition
            fig = root / 'figures' / condition
            out.mkdir(parents=True)
            fig.mkdir(parents=True)
            old = [out / (condition + suffix) for suffix in
                   ('_group_cluster_perm.npz', '_clusters.csv', '_timepoint.csv')]
            old.append(fig / (condition + '_group_cluster_perm.png'))
            for path in old:
                path.write_bytes(b'previous successful run')
            unrelated = out / 'keep_user_notes.txt'
            unrelated.write_text('keep')
            result = self.module.analyze_condition(root / 'input', root / 'results',
                root / 'figures', 's1', 'acc1', 'dot_to_line', n_permutations=16)
            self.assertEqual(result['status'], 'skipped')
            self.assertFalse(any(path.exists() for path in old))
            self.assertEqual(unrelated.read_text(), 'keep')
            status = json.loads((out / 'group_status.json').read_text())
            self.assertEqual(status['status'], 'skipped')
            self.assertEqual(status['n_subjects'], 1)

    def test_real_positive_cluster_run_uses_subject_rows(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for number, level in [(18, .6), (19, .62), (20, .7), (21, .68)]:
                write_subject(root / 'input', payload(f'sub{number}', level))
            self.module.analyze_condition(root / 'input', root / 'results',
                                          root / 'figures', 's1', 'acc1',
                                          'dot_to_line', n_permutations=16)
            out = root / 'results/s1_acc1_dot_to_line_sliding'
            with np.load(out / 's1_acc1_dot_to_line_sliding_group_cluster_perm.npz') as saved:
                self.assertEqual(saved['n_subjects'].item(), 4)
                self.assertEqual(saved['test_subject_curves'].shape, (4, 3))
                self.assertGreater(saved['H0'].size, 0)

    def test_group_writes_real_outputs_and_chance_has_no_significant_cluster(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for number in (18, 19, 20):
                p = payload(f'sub{number}')
                for key in ('scores_test_raw', 'scores_validation_raw'):
                    p[key] = np.full((2, 3), .5)
                p['scores_test_mean'] = p['scores_validation_mean'] = np.full(3, .5)
                write_subject(root / 'input', p)
            result = self.module.analyze_condition(
                root / 'input', root / 'results', root / 'figures',
                's1', 'acc1', 'dot_to_line', n_permutations=16)
            self.assertEqual(result['status'], 'done')
            condition = 's1_acc1_dot_to_line_sliding'
            out = root / 'results' / condition
            for filename in ('included_subjects.csv', 'skipped_subjects.csv',
                             'rejected_subjects.csv', f'{condition}_clusters.csv',
                             f'{condition}_timepoint.csv'):
                self.assertTrue((out / filename).is_file(), filename)
            with np.load(out / f'{condition}_group_cluster_perm.npz') as saved:
                self.assertEqual(saved['test_subject_curves'].shape, (3, 3))
                self.assertFalse(saved['significant_mask'].any())
            self.assertTrue((root / 'figures' / condition /
                             f'{condition}_group_cluster_perm.png').is_file())


if __name__ == '__main__':
    unittest.main()
