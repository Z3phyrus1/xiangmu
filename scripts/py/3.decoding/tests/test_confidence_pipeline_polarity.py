"""Boundary and legacy-provenance regressions for active decoding entrypoints."""
import ast
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import utils


def module(number):
    path = next(ROOT.glob(number + '.0*.py'))
    spec = importlib.util.spec_from_file_location('confidence_pipeline_' + number, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ConfidencePipelinePolarityTests(unittest.TestCase):
    def test_session_generalization_boundary_and_invalid_threshold(self):
        mod = module('6')
        frame = pd.DataFrame(dict(acc1=[0, 1, 0], abs1=[.5, 1., 1.5]))
        acc, conf, good = mod.prepare_labels(frame, 1.)
        np.testing.assert_array_equal(acc, [0, 1, 0])
        np.testing.assert_array_equal(conf, [0, 1, 1])
        self.assertTrue(good.all())
        with self.assertRaises((ValueError, RuntimeError)):
            mod.prepare_labels(frame, np.nan)

    def test_session_sliding_uses_abs1_for_both_confidence_targets(self):
        mod = module('8')
        frame = pd.DataFrame(dict(acc1=[0, 1, 0], acc2=[1, 0, 1],
                                  abs1=[.5, 1., 1.5], abs2=[2., 0., 0.]))
        with contextlib.redirect_stdout(io.StringIO()):
            labels = mod.make_labels(frame, 1.)
        np.testing.assert_array_equal(labels['task1_conf'], [0, 1, 1])
        np.testing.assert_array_equal(labels['task2_conf'], [0, 1, 1])
        np.testing.assert_array_equal(labels['task2_acc'], [1, 0, 1])

    def test_remaining_direct_producers_include_equality(self):
        for relative, wanted in [
            ('19.0.decoding_sliding_gateabs2.py', 'y_conf1'),
            ('../3.decoding(remote)/sliding_script.py', 'y_conf'),
            ('../3.decoding(remote)/generalization_script.py', 'y_train_conf'),
            ('../3.decoding(remote)/generalization_script.py', 'y_test_conf'),
        ]:
            with self.subTest(script=relative, target=wanted):
                tree = ast.parse((ROOT / relative).read_text(encoding='utf-8-sig'))
                assignment = next(node for node in ast.walk(tree)
                                  if isinstance(node, ast.Assign) and any(
                                      isinstance(t, ast.Name) and t.id == wanted for t in node.targets))
                frame = pd.DataFrame(dict(abs1=[.5, 1., 1.5], abs2=[2., 0., 0.]))
                env = dict(np=np, utils=utils, pd=pd, abs1=frame.abs1,
                           w1=1., w_val=1., beh=frame, beh_aligned=frame)
                exec(compile(ast.Module(body=[assignment], type_ignores=[]), relative, 'exec'), env)
                np.testing.assert_array_equal(env[wanted], [0, 1, 1])

    def test_conditioned_group_rejects_legacy_group_names(self):
        mod = module('11')
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = root / 'sub18' / 'sub18_confidence_conditioned_auc.npz'
            path.parent.mkdir()
            values = dict(subject='sub18', analysis='accuracy decoding within confidence conditions',
                          confidence_rule='high=1 if w1 > abs1; low=0 if w1 <= abs1',
                          auc_label='acc1', fit_par_model='sub2', logreg_c=1.,
                          preprocessing_schema='s1-common-mean-v2',
                          baseline=[-1.2, 0.], crop_r1=[-.5, .8], crop_s2=[-.5, .8],
                          n_splits=2, test_size=.2, random_state=12345, resample_hz=100.)
            info = next(iter(mod.LOCKS.values())) if hasattr(mod, 'LOCKS') else next(iter(mod.LOCK_INFO.values()))
            for prefix in (info['low_prefix'], info['high_prefix']):
                values.update({prefix+'_status':'done', prefix+'_scores_mean':[.6, .6],
                               prefix+'_times':[0., .01]})
            np.savez(path, **values)
            other = root / 'sub55' / 'sub55_confidence_conditioned_auc.npz'
            other.parent.mkdir()
            np.savez(other, **{**values, 'subject':'sub55',
                              'confidence_rule':'high=1 if abs1 >= w1; low=0 if abs1 < w1'})
            with patch.object(mod, 'INPUT_ROOT', root), contextlib.redirect_stdout(io.StringIO()):
                group = mod.load_group_data('synthetic', info)
            self.assertEqual(group['subjects'], ['sub55'])
            self.assertIn('confidence', group['skipped'][0]['reason'].lower())

    def test_patterns_only_cannot_mix_new_patterns_into_legacy_score_bundle(self):
        mod = module('3')
        with tempfile.TemporaryDirectory() as name, patch.object(mod.CS, 'RESULTS_ROOT', name):
            folder = Path(name) / 'decoding_idsess' / 'sub18'
            folder.mkdir(parents=True)
            path = folder / 'sub18_Task1Resp_Task2Stim_Confidence_Accuracy_scores.npz'
            np.savez(path, confidence_rule='high=1 if w1 > abs1; low=0 if w1 <= abs1')
            original = path.read_bytes()
            with self.assertRaisesRegex(ValueError, 'confidence'):
                mod.run_sliding_patterns_only({'subject':'sub18'})
            self.assertEqual(path.read_bytes(), original)

    def test_standard_auc_reader_preserves_original_confidence_rule(self):
        mod = module('5')
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / 'sub18_r1_w1_sliding_scores.npz'
            np.savez(path, sub='sub18', load_data='r1', decode_type='w1', decode_method='sliding',
                     label_definition='abs1 < sub2.w1 (w1=1)', scores_mean=[.6, .65], times=[0., .01],
                     baseline=[-1.2, 0.], crop=[-.5, .8], resample_hz=100.,
                     cv_description='synthetic', preprocessing_schema='s1-common-mean-v2')
            with contextlib.redirect_stdout(io.StringIO()):
                group = mod.load_standard_group_data(name, 'r1', 'w1', 'sliding')
            self.assertEqual(group['source_confidence_rules'], ['abs1 < sub2.w1 (w1=1)'])
            np.testing.assert_array_equal(group['data'], [[.6, .65]])

    def test_confidence_generalization_requires_rule_and_audits_legacy(self):
        mod = module('4')
        with tempfile.TemporaryDirectory() as name, patch.object(mod, 'INPUT_ROOT', Path(name)):
            root = Path(name)
            for subject, rule in [('sub18', None), ('sub55', 'high=1 if w1 > abs1; low=0 if w1 <= abs1')]:
                path = root / subject / f'{subject}_generalization_results.npz'
                path.parent.mkdir()
                values = dict(subject=subject, times_train=[0., .01], times_test=[0., .01],
                              scores_gen_conf=np.full((2, 2), .6), conf_status='done')
                if rule is not None:
                    values['confidence_rule'] = rule
                    values['label_confidence'] = 'abs1 < sub2.w1'
                np.savez(path, **values)
            with contextlib.redirect_stdout(io.StringIO()):
                group = mod.load_group_data('scores_gen_conf', mod.CONDITIONS['scores_gen_conf'])
            self.assertEqual(group['subjects'], ['sub55'])
            self.assertTrue(any('legacy_low_lt' in row['reason'] for row in group['metadata_warnings']))

    def test_modern_auc_archives_can_share_partition_without_losing_old_provenance(self):
        base = dict(generalization_schema='paired-cross-stage-v1',
                    preprocessing_schema='s1-common-mean-v2', alignment_method='trial-id',
                    train_lock='r1', test_lock='s2', label_accuracy='acc1',
                    correct_trials_rule='acc1 == 1', cv_description='same folds', ch_names=['Cz'],
                    r1_baseline=[-1.2, 0.], s2_baseline=[-1.2, 0.],
                    r1_crop=[-.5, .3], s2_crop=[-.42, .3],
                    r1_actual_window=[0., .01], s2_actual_window=[0., .01],
                    r1_resample_hz=100., s2_resample_hz=100.,
                    times_train=[0., .01], times_test=[0., .01],
                    scores_gen_conf=np.full((2, 2), .6), conf_status='done', scores_gen_conf_status='done')
        for number in ('4', '7'):
            mod = module(number)
            with self.subTest(number=number), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                for subject, legacy in [('sub18', True), ('sub55', False)]:
                    stage = 'early' if number == '7' else None
                    path = root/subject/stage if stage else root/subject
                    path.mkdir(parents=True)
                    name_part = subject+'_early' if stage else subject
                    values = dict(base, subject=subject,
                        label_confidence='abs1 < sub2.w1' if legacy else 'abs1 >= sub2.w1',
                        confidence_rule='high confidence = w1 > abs1' if legacy else utils.CS.CONFIDENCE_RULE)
                    if stage:
                        values['session_set'] = stage
                    if not legacy:
                        values['confidence_label_schema'] = utils.CS.CONFIDENCE_LABEL_SCHEMA
                    np.savez(path/(name_part+'_generalization_results.npz'), **values)
                with patch.object(mod, 'INPUT_ROOT', root), contextlib.redirect_stdout(io.StringIO()):
                    group = mod.load_group_data('scores_gen_conf', 'early' if number == '7' else mod.CONDITIONS['scores_gen_conf'])
                self.assertEqual(group['subjects'], ['sub18', 'sub55'])
                self.assertTrue(any('source_rule=high confidence = w1 > abs1' in row['reason'] for row in group['metadata_warnings']))


if __name__ == '__main__':
    unittest.main()
