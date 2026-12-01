"""Real sklearn/MNE calls on explicitly synthetic EEG, never research results."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mne
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import get_scorer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CATEGORY = ROOT.name.split('3.decoding_')[1]


def load(name):
    path = ROOT / name
    spec = importlib.util.spec_from_file_location('stage_test_' + name[:4].replace('.', '_'), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def data():
    rng = np.random.RandomState(51)
    y = np.tile([0, 1], 12)
    x = rng.normal(size=(24, 3, 16))*.2
    z = rng.normal(size=(24, 3, 31))*.2
    x[:, 0] += (2*y-1)[:, None]*3
    z[:, 0] -= (2*y-1)[:, None]*3
    x[:, :, -1] = 10000
    z[:, :, -1] = -10000
    return dict(X_s1=x, X_s2=z, y=y, s1_times=np.arange(15, 31)/100.,
                s2_times=np.arange(31)/100., trial_keys=np.array(['trial:%d'%i for i in range(24)]),
                ch_names=np.array(['F3', 'Cz', 'P4']))


class StagePFITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load('40.0.single_subject_confidence_pfi_stages.py')
        cls.inputs = data()
        cls.calls = []
        def actual_api(model, x, y, **kw):
            cls.calls.append((model, x.copy(), y.copy(), kw.copy()))
            return permutation_importance(model, x, y, **kw)
        with patch.object(cls.m, 'permutation_importance', side_effect=actual_api):
            cls.result = cls.m.compute_importance(**cls.inputs, n_splits=1, n_repeats=1, n_jobs=1)

    def test_actual_api_each_cell_heldout_trials_and_half_open_windows(self):
        r = self.result
        self.assertEqual(len(self.calls), 15*30)
        self.assertEqual(r['cell_importance'].shape, (1, 15, 30, 3))
        self.assertEqual(r['window_repeats'].shape, (1, 3, 3, 1))
        self.assertEqual(r['subject_importance'].shape, (3, 3))
        np.testing.assert_allclose(r['source_times'], np.arange(15, 30)/100.)
        np.testing.assert_allclose(r['target_times'], np.arange(30)/100.)
        model, X, labels, options = self.calls[0]
        tr, te = r['train_indices'][0], r['test_indices'][0]
        self.assertFalse(set(tr) & set(te))
        np.testing.assert_allclose(model[0].mean_, self.inputs['X_s1'][tr, :, 0].mean(axis=0))
        np.testing.assert_allclose(X, self.inputs['X_s2'][te, :, 0])
        np.testing.assert_array_equal(labels, self.inputs['y'][te])
        self.assertEqual(options['scoring'], 'roc_auc')
        for stage in range(3):
            expected = r['cell_importance'][:, :, stage*10:(stage+1)*10].mean(axis=(1, 2))
            np.testing.assert_allclose(r['window_repeats'][:, stage].mean(axis=-1), expected)
        self.assertTrue(np.any(r['subject_importance'] < 0))

    def test_numerics_match_independent_pipeline_and_api(self):
        r, d = self.result, self.inputs
        tr, te = r['train_indices'][0], r['test_indices'][0]
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1., solver='liblinear',
            penalty='l1', class_weight='balanced', random_state=12345, max_iter=3000))
        model.fit(d['X_s1'][tr, :, 0], d['y'][tr])
        reference = permutation_importance(model, d['X_s2'][te, :, 0], d['y'][te],
            scoring='roc_auc', n_repeats=1, random_state=int(r['shuffle_seeds'][0]), n_jobs=1)
        np.testing.assert_allclose(r['cell_importance'][0, 0, 0], reference.importances_mean)
        self.assertAlmostEqual(r['baseline_auc'][0, 0, 0], get_scorer('roc_auc')(model, d['X_s2'][te, :, 0], d['y'][te]))

    def test_missing_samples_and_bad_trial_keys_fail_before_fitting(self):
        d = data()
        d['s1_times'] = d['s1_times'] + .01
        with self.assertRaises(ValueError):
            self.m.compute_importance(**d, n_splits=1, n_repeats=1)

    def test_generator_emits_independent_python_shell_and_cohort_manifest(self):
        import json
        generator=load('40.1.generate_jobs_confidence_pfi_stages.py')
        with tempfile.TemporaryDirectory() as name:
            out=Path(name)/'jobs'
            with patch.multiple(generator,n_splits=2,n_repeats=1):
                generator.generate_subject_bundle(['sub1','sub2'],out)
            scripts=list(out.glob('decode_*.py'))
            self.assertEqual(len(scripts),2)
            self.assertEqual(len(list(out.glob('proc_*.sh'))),2)
            manifest=json.loads((out/'subjects.json').read_text())
            self.assertEqual(manifest['subjects'],['sub1','sub2'])
            self.assertEqual(manifest['category'],CATEGORY)
            for path in scripts:
                spec=importlib.util.spec_from_file_location('generated_stage_pfi',path)
                mod=importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                self.assertEqual(mod.n_splits,2)
                self.assertEqual(mod.n_repeats,1)
                self.assertIn(mod.sub,path.name)
            self.assertTrue((out/'cross_generalization_inputs.py').is_file())
            with self.assertRaises(FileExistsError):
                generator.generate_subject_bundle(['sub1'],out)
        d = data()
        d['trial_keys'][0] = d['trial_keys'][1]
        with self.assertRaises(ValueError):
            self.m.compute_importance(**d, n_splits=1, n_repeats=1)

    def test_subject_failure_invalidates_only_this_joint_pfi_figure(self):
        import json
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            group=root/'results/group_confidence_pfi_three_stage_discrete_vs_nondiscrete'
            fig=root/'figures/group_confidence_pfi_three_stage_discrete_vs_nondiscrete'
            group.mkdir(parents=True); fig.mkdir(parents=True)
            schema='confidence-pfi-three-stage-category-comparison-v1'
            (group/'status.json').write_text(json.dumps(dict(schema=schema,status='done')))
            self.m.atomic_save(group/'comparison.npz',dict(schema=schema,status='done'))
            old=fig/'confidence_pfi_stage_comparison.png'
            old.write_bytes(b'old PNG')
            keep=fig/'keep.txt'; keep.write_text('user note')
            with patch.object(self.m,'load_subject_data',side_effect=FileNotFoundError('EEG missing')):
                with self.assertRaises(FileNotFoundError):
                    self.m.run_subject('sub1',root/'subjects',root,n_splits=1,n_repeats=1)
            self.assertFalse(old.exists())
            self.assertEqual(keep.read_text(),'user note')
            self.assertEqual(json.loads((group/'status.json').read_text())['status'],'stale')
            with np.load(self.m.subject_path(root/'subjects','sub1'),allow_pickle=False) as d:
                self.assertEqual(d['status'].item(),'error')


if __name__ == '__main__':
    unittest.main()
