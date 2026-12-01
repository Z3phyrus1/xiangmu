import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mne
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location('stage_group_test', ROOT/'41.0.group_confidence_pfi_stage_topomaps.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class StageGroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load()

    def payload(self, subject, category, shift):
        core = self.m.core()
        names = np.array(['F3','F4','Cz','P3','P4'])
        info = mne.create_info(names.tolist(),100,'eeg').set_montage('standard_1020')
        rng = np.random.RandomState(int(subject[3:]))
        values = rng.normal(shift,.002,size=(2,15,30,5))
        window = np.stack([values[:,:,j*10:(j+1)*10].mean(axis=(1,2)) for j in range(3)],axis=1)[...,None]
        return dict(schema=core.SCHEMA, status='done', subject=subject, category=category,
            train_lock='s1', test_lock='s2', target='w1',label_definition='abs1 >= sub2.w1',
            source_window=[.15,.3],target_windows=core.WINDOWS,
            source_times=np.arange(15,30)/100.,target_times=np.arange(30)/100.,
            windows_stop_exclusive=True,feature_definition='channel at one S2 time; average delta AUC after cellwise PFI',
            n_splits=2,n_repeats=1,n_jobs=1,test_size=.2,random_state=12345,c_value=1.,max_iter=3000,
            model_config_json=core.json_text(dict(C=1.,penalty='l1',solver='liblinear',class_weight='balanced',
                max_iter=3000,scaler='StandardScaler',seed=12345)),
            preprocessing_json=core.json_text(dict(baseline='common S1',resample_hz=100)),
            input_sha256='1'*64,trial_keys=np.array([subject+':'+str(i) for i in range(20)]),
            labels=np.tile([0,1],10),train_indices=np.tile(np.arange(16),(2,1)),
            test_indices=np.tile(np.arange(16,20),(2,1)),
            cell_importance=values,window_repeats=window,subject_importance=window.mean(axis=(0,3)),
            baseline_auc=np.full((2,15,30),.6),ch_names=names,
            ch_pos=np.array([ch['loc'][:3] for ch in info['chs']]))

    def write(self, root, payload):
        path = self.m.core().subject_path(root,payload['subject'],payload['category'])
        self.m.core().atomic_save(path,payload)
        return path

    def test_one_sample_t_and_negative_maps(self):
        from scipy.stats import ttest_1samp
        names = ['F3', 'F4', 'Cz', 'P3', 'P4']
        info = mne.create_info(names, 100., 'eeg').set_montage('standard_1020')
        adjacency, _ = mne.channels.find_ch_adjacency(info, 'eeg')
        values = np.random.RandomState(4).normal(.03, .002, (12, 3, 5))
        np.testing.assert_allclose(self.m._one_sample_t(values), ttest_1samp(values, 0., axis=0).statistic)
        positive = self.m.within_maps(values, adjacency, n_permutations=64)
        self.assertEqual(positive['tail'], 1)
        self.assertTrue(positive['significant_mask'].any())
        negative = self.m.within_maps(-values, adjacency, n_permutations=32)
        self.assertFalse(negative['significant_mask'].any())

    def test_loader_preserves_legacy_pfi_and_rejects_wrong_category(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            payload = self.payload('sub18', 'discrete', .002)
            payload['label_definition'] = 'abs1 < sub2.w1'
            path = self.write(root, payload)
            item = self.m.load_subject(path, 'discrete', 'sub18')
            np.testing.assert_array_equal(item['maps'], payload['subject_importance'])
            self.assertEqual(item['confidence_polarity'], 'legacy_low_lt')
            with self.assertRaises(ValueError):
                self.m.load_subject(path, 'nondiscrete', 'sub18')

    def test_loader_rejects_bad_trial_partition(self):
        with tempfile.TemporaryDirectory() as temp:
            payload = self.payload('sub18', 'discrete', .002)
            payload['test_indices'][0, 0] = 0
            path = self.write(Path(temp), payload)
            with self.assertRaisesRegex(ValueError, 'Overlapping'):
                self.m.load_subject(path, 'discrete', 'sub18')

    def test_discrete_only_run_exports_three_stage_maps_and_auc(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            auc = []
            for number in range(18, 22):
                payload = self.payload('sub%d' % number, 'discrete', .002)
                payload['baseline_auc'] += (number - 18) * .01
                auc.append([payload['baseline_auc'][:, :, j * 10:(j + 1) * 10].mean() for j in range(3)])
                self.write(root / 'inputs', payload)
            result = self.m.run_group(root / 'inputs', root / 'out', root / 'figures', n_permutations=32)
            np.testing.assert_allclose(result['stage_roc_auc'], auc)
            np.testing.assert_allclose(result['stage_roc_auc_sd'], np.std(auc, axis=0, ddof=1))
            self.assertEqual(result['maps'].shape, (4, 3, 5))
            self.assertFalse(any('nondiscrete' in key or 'difference' in key for key in result))
            rows = pd.read_csv(root / 'out' / 'subject_stage_roc_auc.csv')
            self.assertEqual(len(rows), 12)
            self.assertEqual(set(rows['category']), {'discrete'})
            self.assertTrue((root / 'figures' / 'confidence_pfi_stages_discrete.png').read_bytes().startswith(b'\x89PNG'))
            self.assertTrue((root / 'figures' / 'confidence_pfi_stages_discrete.pdf').read_bytes().startswith(b'%PDF'))

    def test_single_column_white_rings_route_to_three_stages(self):
        import matplotlib.pyplot as plt
        names = np.array(['F3', 'F4', 'Cz', 'P3', 'P4'])
        info = mne.create_info(names.tolist(), 100., 'eeg').set_montage('standard_1020')
        maps = np.random.RandomState(12).normal(.01, .002, (8, 3, 5))
        mask = np.zeros((3, 5), bool)
        mask[0, 0] = mask[1, 1] = mask[2, 2] = True
        original = self.m.mne.viz.plot_topomap
        seen = []
        def capture(*args, **kwargs):
            seen.append(kwargs['mask'].copy())
            return original(*args, **kwargs)
        with patch.object(self.m.mne.viz, 'plot_topomap', side_effect=capture):
            figure = self.m.topomap_figure(maps, names, info, mask, stage_roc_auc=np.full((8, 3), .6))
        try:
            self.assertEqual(len(seen), 3)
            np.testing.assert_array_equal(seen, mask)
            self.assertEqual(len(figure.axes), 4)
            self.assertTrue(all('discrete' in axis.get_title() for axis in figure.axes[:3]))
        finally:
            plt.close(figure)

    def test_missing_subject_and_plot_failure_do_not_keep_success(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for number in range(18, 22):
                self.write(root / 'inputs', self.payload('sub%d' % number, 'discrete', .002))
            self.m.run_group(root / 'inputs', root / 'out', root / 'figures', n_permutations=16)
            with patch.object(self.m, 'topomap_figure', side_effect=RuntimeError('synthetic rendering failure')):
                with self.assertRaisesRegex(RuntimeError, 'rendering'):
                    self.m.run_group(root / 'inputs', root / 'out', root / 'figures', n_permutations=16)
            self.assertFalse((root / 'out' / 'group.npz').exists())
            self.assertFalse(list((root / 'figures').glob('*.png')))


if __name__ == '__main__':
    unittest.main()

