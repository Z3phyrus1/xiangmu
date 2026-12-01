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
        'dot_line_group_test', ROOT / '39.0.group_dot_line_cross_decoding_cluster.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def payload(subject='sub18', level=.6):
    raw = np.array([[level, level+.02, level-.01],
                    [level+.02, level, level+.01]])
    return dict(analysis_kind='dot_line_cross_decoding', schema_version=3, category='nondiscrete',
                sub=subject, load_data='s1', decode_type='acc1',
                direction='dot_to_line', decode_method='sliding', task_stage='task1',
                scores_test_raw=raw, scores_test_mean=raw.mean(axis=0),
                times=np.array([-.01, 0., .01]), n_splits=2, test_size=.2,
                train_fraction=.8, sampling_scheme='stratified_source_subsample',
                random_state=12345, n_jobs=1, logreg_c=1., penalty='l1',
                solver='liblinear', class_weight='balanced', max_iter=3000,
                preprocessing_schema='s1-common-mean-v2', baseline=[-1.2, 0.],
                crop=[-.5, .3], resample_hz=100., label_rule='acc1', w1=np.nan,
                ch_names=['Cz', 'Pz'], source_sessions=['sess1'],
                target_sessions=['sess2'],
                train_indices=[list(range(8)), list(range(2, 10))],
                unused_indices=[[8, 9], [0, 1]], test_indices=[10, 11, 12, 13],
                y=[0, 1]*7)


def write_subject(root, values):
    subject = values['sub']
    folder = Path(root) / subject
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{subject}_s1_acc1_dot_to_line_sliding_scores_nondiscrete.npz'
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
            self.assertNotIn('validation_curves', data)

    def test_unused_source_trials_may_have_one_class(self):
        with tempfile.TemporaryDirectory() as name:
            values = {**payload(), 'y': [0]*7 + [1, 0, 0, 0, 1, 0, 1]}
            path = write_subject(name, values)
            item = self.module.load_subject(path, 'sub18', 's1', 'acc1', 'dot_to_line')
            np.testing.assert_allclose(item['test_curve'], [.61, .61, .6])
            self.assertNotIn('validation_curve', item)

    def test_legacy_schema_and_missing_protocol_metadata_are_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            for field in ('schema_version', 'train_fraction', 'sampling_scheme', 'unused_indices'):
                with self.subTest(field=field):
                    values = payload()
                    if field == 'schema_version':
                        values[field] = 2
                    else:
                        values.pop(field)
                    path = write_subject(name, values)
                    with self.assertRaisesRegex(ValueError, field):
                        self.module.load_subject(path, 'sub18', 's1', 'acc1', 'dot_to_line')

    def test_other_category_and_unmarked_results_are_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            for wrong in ('nondiscrete' == 'discrete' and 'nondiscrete' or 'discrete', None):
                values = payload()
                if wrong is None:
                    values.pop('category')
                else:
                    values['category'] = wrong
                path = write_subject(name, values)
                with self.assertRaisesRegex(ValueError, 'category'):
                    self.module.load_subject(path, 'sub18', 's1', 'acc1', 'dot_to_line')
            path = write_subject(name, payload())
            status = path.with_name(path.name.replace('_scores_nondiscrete.npz', '_status_nondiscrete.json'))
            status.write_text(json.dumps(dict(sub='sub18', load_data='s1', decode_type='acc1',
                direction='dot_to_line', category='wrong', status='complete')), encoding='utf-8')
            data = self.module.collect_condition(name, 's1', 'acc1', 'dot_to_line')
            self.assertEqual(data['subjects'], [])
            self.assertIn('category', data['rejected'][0]['reason'])

    def test_invalid_arrays_identity_and_audit_are_rejected(self):
        changes = [dict(sub='sub99'), dict(times=[0., -.01, .01]),
                   dict(scores_test_mean=[.1, .1, .1]),
                   dict(scores_test_raw=[[1.1, .5, .5], [.6, .6, .6]]),
                   dict(scores_test_raw=[[np.nan, .5, .5], [.6, .6, .6]]),
                   dict(direction='line_to_dot'),
                   dict(train_indices=[[0, 10], [1, 2]]),
                   dict(train_fraction=.7), dict(train_fraction=np.nan),
                   dict(sampling_scheme='stratified_shuffle_split'),
                   dict(train_indices=[list(range(6)), list(range(2, 8))],
                        unused_indices=[list(range(6, 10)), [0, 1, 8, 9]]),
                   dict(unused_indices=[[8, 10], [0, 1]]),
                   dict(unused_indices=[[0, 9], [0, 1]]),
                   dict(y=[0]*10 + [0, 1, 0, 1]),
                   dict(y=[0, 1]*5 + [0]*4)]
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

    def test_mixed_sampling_fractions_are_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            write_subject(name, payload('sub18'))
            values = {**payload('sub19'), 'test_size': .3, 'train_fraction': .7,
                      'train_indices': [list(range(7)), list(range(3, 10))],
                      'unused_indices': [[7, 8, 9], [0, 1, 2]]}
            write_subject(name, values)
            data = self.module.collect_condition(name, 's1', 'acc1', 'dot_to_line')
            self.assertEqual(data['subjects'], ['sub18'])
            self.assertIn('configuration differs', data['rejected'][0]['reason'])
            self.assertIn('test_size', data['rejected'][0]['reason'])

    def test_skipped_status_excludes_old_scores(self):
        with tempfile.TemporaryDirectory() as name:
            path = write_subject(name, payload())
            status = path.with_name(path.name.replace('_scores_nondiscrete.npz', '_status_nondiscrete.json'))
            status.write_text(json.dumps(dict(status='skipped', reason='one class',
                                              sub='sub18', category='nondiscrete', load_data='s1',
                                              decode_type='acc1', direction='dot_to_line')),
                              encoding='utf-8')
            data = self.module.collect_condition(name, 's1', 'acc1', 'dot_to_line')
            self.assertEqual(data['subjects'], [])
            self.assertEqual(data['skipped'][0]['reason'], 'one class')

    def test_subject_specific_threshold_and_execution_jobs_may_differ(self):
        with tempfile.TemporaryDirectory() as name:
            for subject, threshold, jobs in [('sub18', .7, 1), ('sub19', 1.2, 4)]:
                p = {**payload(subject), 'decode_type': 'w1', 'w1': threshold,
                     'label_rule': 'abs1 >= subject_w1', 'n_jobs': jobs}
                folder = Path(name) / subject
                folder.mkdir()
                np.savez_compressed(folder / f'{subject}_s1_w1_dot_to_line_sliding_scores_nondiscrete.npz', **p)
            data = self.module.collect_condition(name, 's1', 'w1', 'dot_to_line')
            self.assertEqual(data['subjects'], ['sub18', 'sub19'])

    def test_auc_accepts_explicit_legacy_rule_and_records_actual_fit_polarity(self):
        with tempfile.TemporaryDirectory() as name:
            for subject, rule in [('sub18', 'abs1 < subject_w1'), ('sub19', 'abs1 >= subject_w1')]:
                p = {**payload(subject), 'decode_type': 'w1', 'w1': 1., 'label_rule': rule}
                folder = Path(name) / subject
                folder.mkdir()
                np.savez_compressed(folder / f'{subject}_s1_w1_dot_to_line_sliding_scores_nondiscrete.npz', **p)
            data = self.module.collect_condition(name, 's1', 'w1', 'dot_to_line')
            self.assertEqual(data['subjects'], ['sub18', 'sub19'])
            self.assertEqual([r['confidence_polarity'] for r in data['included']], ['legacy_low_lt', 'high_ge'])
            self.assertEqual(data['included'][0]['label_rule'], 'abs1 < subject_w1')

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
                   ('_group_cluster_perm_nondiscrete.npz', '_clusters_nondiscrete.csv', '_timepoint_nondiscrete.csv')]
            old.append(fig / (condition + '_group_cluster_perm_nondiscrete.png'))
            for path in old:
                path.write_bytes(b'previous successful run')
            unrelated = out / 'keep_user_notes.txt'
            unrelated.write_text('keep')
            result = self.module.analyze_condition(root / 'input', root / 'results',
                root / 'figures', 's1', 'acc1', 'dot_to_line', n_permutations=16)
            self.assertEqual(result['status'], 'skipped')
            self.assertFalse(any(path.exists() for path in old))
            self.assertEqual(unrelated.read_text(), 'keep')
            status = json.loads((out / 'group_status_nondiscrete.json').read_text())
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
            with np.load(out / 's1_acc1_dot_to_line_sliding_group_cluster_perm_nondiscrete.npz') as saved:
                self.assertEqual(saved['n_subjects'].item(), 4)
                self.assertEqual(saved['category'].item(), 'nondiscrete')
                self.assertEqual(saved['schema_version'].item(), 3)
                self.assertEqual(saved['train_fraction'].item(), .8)
                self.assertEqual(saved['sampling_scheme'].item(), 'stratified_source_subsample')
                self.assertEqual(saved['test_subject_curves'].shape, (4, 3))
                self.assertGreater(saved['H0'].size, 0)

    def test_group_writes_real_outputs_and_chance_has_no_significant_cluster(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for number in (18, 19, 20):
                p = payload(f'sub{number}')
                p['scores_test_raw'] = np.full((2, 3), .5)
                p['scores_test_mean'] = np.full(3, .5)
                write_subject(root / 'input', p)
            result = self.module.analyze_condition(
                root / 'input', root / 'results', root / 'figures',
                's1', 'acc1', 'dot_to_line', n_permutations=16)
            self.assertEqual(result['status'], 'done')
            self.assertNotIn('validation_curves', result)
            condition = 's1_acc1_dot_to_line_sliding'
            out = root / 'results' / condition
            for filename in ('included_subjects_nondiscrete.csv', 'skipped_subjects_nondiscrete.csv',
                             'rejected_subjects_nondiscrete.csv', f'{condition}_clusters_nondiscrete.csv',
                             f'{condition}_timepoint_nondiscrete.csv'):
                self.assertTrue((out / filename).is_file(), filename)
            with np.load(out / f'{condition}_group_cluster_perm_nondiscrete.npz') as saved:
                self.assertEqual(saved['test_subject_curves'].shape, (3, 3))
                self.assertFalse(saved['significant_mask'].any())
                self.assertFalse(any('validation' in key for key in saved.files))
            columns = (out / f'{condition}_timepoint_nondiscrete.csv').read_text().splitlines()[0]
            self.assertNotIn('validation', columns)
            self.assertTrue((root / 'figures' / condition /
                             f'{condition}_group_cluster_perm_nondiscrete.png').is_file())


if __name__ == '__main__':
    unittest.main()
