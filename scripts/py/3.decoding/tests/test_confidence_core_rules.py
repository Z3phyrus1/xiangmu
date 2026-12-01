"""Confidence boundaries and explicit, non-destructive legacy AUC compatibility."""
import ast
from pathlib import Path
import re
import tempfile
import types
import unittest

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[4]
UTILS = [PROJECT / p for p in (
    'scripts/utils.py', 'scripts/py/utils.py',
    'scripts/py/1.preprocessing/utils.py', 'scripts/py/3.decoding/utils.py',
    'scripts/py/3.decoding(remote)/utils.py',
    'scripts/py/3.decoding_discrete/utils.py',
    'scripts/py/3.decoding_nondiscrete/utils.py',
    'scripts/py/eeg_common_baseline_v2/utils.py',
)]


def load_contract(path):
    """Execute real shared functions without loading unrelated EEG dependencies."""
    settings = path.with_name('common_settings.py')
    if not settings.exists():
        settings = PROJECT / 'scripts/py/common_settings.py'
    setting_tree = ast.parse(settings.read_text(encoding='utf-8-sig'))
    constant_names = {'CONFIDENCE_RULE', 'CONFIDENCE_LABEL_SCHEMA',
                      'CONFIDENCE_LABEL_DEFINITION', 'CONFIDENCE_HIGH_VALUE',
                      'CONFIDENCE_LOW_VALUE'}
    constants = {}
    for node in setting_tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in constant_names:
                    constants[target.id] = ast.literal_eval(node.value)
    settings_ns = types.SimpleNamespace(
        LOCK_CONFIGS={'s1': {'accuracy_column': 'acc1'}, 's2': {'accuracy_column': 'acc2'}},
        VALID_DECODE_TYPES=('acc', 'acc1', 'acc2', 'w1', 'c'),
        VALID_DECODE_METHODS=('sliding', 'generalization'),
        PREPROCESSING_SCHEMA='s1-common-mean-v2', **constants)
    names = {'make_confidence_label', 'get_subject_w1', 'clean_column_names',
             'confidence_rule_polarity', 'confidence_auc_partition_rule',
             'resolve_decoding_request', 'select_sliding_label',
             'get_behavior_binary_label', 'get_behavior_accuracy_label',
             '_npz_scalar_text', 'discover_standard_results',
             'save_standard_sliding_npz', 'generalization_result_metadata',
             'validate_generalization_result'}
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    nodes = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {'np': np, 'pd': pd, 're': re, 'Path': Path, 'CS': settings_ns}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return types.SimpleNamespace(**namespace)


class ConfidenceCoreRulesTests(unittest.TestCase):
    def test_below_equal_above_are_low_high_high_in_every_active_copy(self):
        behavior = pd.DataFrame({'abs1': ['0.49', '0.5', '0.51']}, index=[30, 10, 20])
        for path in UTILS:
            with self.subTest(path=path):
                labels, values = load_contract(path).make_confidence_label(behavior, .5)
                np.testing.assert_array_equal(labels, [0, 1, 1])
                np.testing.assert_array_equal(values, [.49, .5, .51])
                np.testing.assert_array_equal(behavior.index, [30, 10, 20])

    def test_nonfinite_or_malformed_confidence_inputs_are_rejected(self):
        for path in UTILS:
            api = load_contract(path)
            for value in (np.nan, np.inf, -np.inf, 'bad'):
                with self.subTest(path=path, abs1=value):
                    with self.assertRaisesRegex(RuntimeError, 'finite|有限|NaN|非数字'):
                        api.make_confidence_label(pd.DataFrame({'abs1': [.2, value]}), .5)
                with self.subTest(path=path, w1=value):
                    with self.assertRaisesRegex(ValueError, 'w1'):
                        api.make_confidence_label(pd.DataFrame({'abs1': [.2]}), value)

    def test_request_and_selected_labels_identify_new_positive_class(self):
        behavior = pd.DataFrame({'abs1': [.49, .5, .51], 'acc1': [1, 0, 1]})
        for path in UTILS:
            api = load_contract(path)
            if not hasattr(api, 'resolve_decoding_request'):
                continue
            with self.subTest(path=path):
                request = api.resolve_decoding_request('sub18', 's1', 'w1', 'sliding')
                labels, rule = api.select_sliding_label(behavior, request, .5)
                np.testing.assert_array_equal(labels, [0, 1, 1])
                self.assertEqual(rule, 'abs1 >= sub2.w1 (w1=0.5)')
                self.assertEqual(request['label_definition'], 'abs1 >= sub2.w1')
                self.assertEqual(request['confidence_label_schema'], 'confidence-high-ge-w1-v2')
                self.assertEqual((request['positive_class'], request['positive_class_value']), ('high', 1))
                self.assertEqual((request['negative_class'], request['negative_class_value']), ('low', 0))
                accuracy = api.resolve_decoding_request('sub18', 's1', 'acc', 'sliding')
                np.testing.assert_array_equal(api.select_sliding_label(behavior, accuracy)[0], [1, 0, 1])
                self.assertNotIn('confidence_label_schema', accuracy)

    def test_known_old_and_new_rules_share_only_an_unordered_auc_partition(self):
        rules = {
            'abs1 >= sub2.w1': 'high_ge',
            'abs1 >= subject_w1 (w1=5e-1)': 'high_ge',
            'high=1 if abs1 >= w1; low=0 if abs1 < w1': 'high_ge',
            'high confidence = abs1 >= fit_par[model=="sub2"].w1': 'high_ge',
            'abs1 >= fit_par first valid subject w1': 'high_ge',
            'abs1 < sub2.w1': 'legacy_low_lt',
            'abs1 < subject_w1 (w1=0.5)': 'legacy_low_lt',
            'high confidence = w1 > abs1': 'legacy_low_lt',
            'high=1 if w1 > abs1; low=0 if w1 <= abs1': 'legacy_low_lt',
            'abs1 < fit_par first valid subject w1': 'legacy_low_lt',
        }
        for path in UTILS:
            api = load_contract(path)
            for rule, expected in rules.items():
                with self.subTest(path=path, rule=rule):
                    self.assertEqual(api.confidence_rule_polarity(rule), expected)
                    self.assertEqual(api.confidence_auc_partition_rule(rule),
                                     'abs1 < sub2.w1 | abs1 >= sub2.w1')

    def test_unknown_or_nonfinite_rules_never_gain_auc_compatibility(self):
        rules = ('abs2 >= sub2.w1', 'abs1 > sub2.w1', 'abs1 <= sub2.w1',
                 'abs1 < sub2.w1 garbage', 'abs1 >= subject_w1 (w1=nan)',
                 'abs1 < sub2.w1 (w1=inf)', 'abs1 < sub2.w1 (w1=bad)',
                 'high=1 if abs1 >= w1; low=0 if abs1 >= w1', '')
        for path in UTILS:
            api = load_contract(path)
            for rule in rules:
                with self.subTest(path=path, rule=rule):
                    with self.assertRaises(ValueError):
                        api.confidence_rule_polarity(rule)
                    with self.assertRaises(ValueError):
                        api.confidence_auc_partition_rule(rule)

    def test_subject_w1_must_be_finite_before_decoding(self):
        for path in UTILS:
            api = load_contract(path)
            for w1 in (np.inf, -np.inf, np.nan):
                with self.subTest(path=path, w1=w1):
                    with self.assertRaises(RuntimeError):
                        api.get_subject_w1(pd.DataFrame({'model': ['sub2'], 'id': [18], 'w1': [w1]}), 18)

    def test_legacy_generalization_needs_explicit_auc_opt_in_and_keeps_source(self):
        bundle = dict(subject='sub18', generalization_schema='paired-cross-stage-v1',
                      preprocessing_schema='s1-common-mean-v2', alignment_method='trial-id',
                      train_lock='r1', test_lock='s2', label_accuracy='acc1',
                      label_confidence='abs1 < sub2.w1', correct_trials_rule='acc1 == 1',
                      cv_description='same folds', ch_names=['Cz'], r1_baseline=[-1.2, 0],
                      s2_baseline=[-1.2, 0], r1_crop=[-.5, .3], s2_crop=[-.42, .3],
                      r1_actual_window=[-.5, .3], s2_actual_window=[-.42, .3],
                      r1_resample_hz=100, s2_resample_hz=100,
                      confidence_rule='high confidence = w1 > abs1')
        for path in UTILS:
            api = load_contract(path)
            if not hasattr(api, 'validate_generalization_result'):
                continue
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    api.validate_generalization_result(bundle, 'sub18')
                meta, warning = api.validate_generalization_result(
                    bundle, 'sub18', allow_legacy_confidence_auc=True)
                self.assertEqual(meta['label_confidence'].item(), 'abs1 < sub2.w1')
                self.assertEqual(meta['confidence_rule'].item(), 'high confidence = w1 > abs1')
                self.assertIn('legacy', warning.lower())

    def test_accuracy_only_generalization_keeps_unrelated_old_confidence_provenance(self):
        bundle = dict(subject='sub18', label_confidence='abs1 < sub2.w1',
                      confidence_rule='high confidence = w1 > abs1')
        for path in UTILS:
            api = load_contract(path)
            if not hasattr(api, 'validate_generalization_result'):
                continue
            with self.subTest(path=path):
                meta, _ = api.validate_generalization_result(
                    bundle, 'sub18', confidence_target_used=False)
                self.assertEqual(meta['label_confidence'].item(), 'abs1 < sub2.w1')
                self.assertEqual(meta['confidence_rule'].item(), 'high confidence = w1 > abs1')

    def test_legacy_auc_discovery_keeps_original_provenance_and_rejects_patterns(self):
        for path in UTILS:
            api = load_contract(path)
            if not hasattr(api, 'discover_standard_results'):
                continue
            category = ('_discrete' if path.parent.name == '3.decoding_discrete' else
                        '_nondiscrete' if path.parent.name == '3.decoding_nondiscrete' else '')
            with self.subTest(path=path), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for suffix in ('scores', 'gateabs2_scores', 'early_scores', 'late_scores', 'patterns'):
                    old = root / f'sub18_s1_w1_sliding_{suffix}{category}.npz'
                    new = root / f'sub19_s1_w1_sliding_{suffix}{category}.npz'
                    for target, subject, rule in ((old, 'sub18', 'abs1 < sub2.w1 (w1=0.5)'),
                                                  (new, 'sub19', 'abs1 >= sub2.w1 (w1=0.5)')):
                        np.savez(target, sub=subject, load_data='s1', decode_type='w1',
                                 decode_method='sliding', label_definition=rule)
                    before = old.read_bytes()
                    accepted, rejected = api.discover_standard_results(root, 's1', 'w1', 'sliding', suffix)
                    self.assertEqual(set(accepted), {new} if suffix == 'patterns' else {old, new})
                    self.assertEqual('sub18' in rejected, suffix == 'patterns')
                    self.assertEqual(old.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
