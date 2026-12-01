"""Numbered entries must keep each sliding/generalization workflow together."""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXPECTED = {
    "all": (3, ("standard",)),
    "session_compare": (7, ("session_compare", "session_legacy")),
    "confidence_conditioned": (11, ("confidence_conditioned",)),
    "confidence_distance": (15, ("confidence_distance",)),
    "gateabs2": (19, ("gateabs2",)),
    "confidence_by_difficulty": (23, ("confidence_by_difficulty",)),
}


def load_script(path):
    spec = importlib.util.spec_from_file_location("layout_" + path.stem.replace(".", "_"), path)
    module = importlib.util.module_from_spec(spec)
    with patch.object(Path, "mkdir"):
        spec.loader.exec_module(module)
    return module


class FunctionalLayoutTests(unittest.TestCase):
    def setUp(self):
        path = ROOT / "analysis_layout.py"
        self.assertTrue(path.exists(), "The functional decoding layout has not been implemented")
        self.layout = load_script(path)

    def test_six_blocks_follow_the_requested_numbering_and_cover_all_families(self):
        import temporal_inputs
        families = []
        for name, (base, expected_families) in EXPECTED.items():
            with self.subTest(profile=name):
                profile = self.layout.PROFILES[name]
                self.assertEqual(profile["base"], base)
                self.assertEqual(tuple(profile["families"]), expected_families)
                for key, prefix in (("sliding_subject", f"{base}.0."),
                                    ("sliding_generator", f"{base}.1."),
                                    ("sliding_group", f"{base + 1}.0."),
                                    ("generalization_subject", f"{base + 2}.0."),
                                    ("generalization_generator", f"{base + 2}.1."),
                                    ("generalization_group", f"{base + 3}.0.")):
                    self.assertTrue(profile[key].startswith(prefix))
                    self.assertTrue((ROOT / profile[key]).is_file(), profile[key])
                families.extend(profile["families"])
        self.assertEqual(set(families), set(temporal_inputs.FAMILIES) - {"sliding_all"})
        self.assertEqual(len(families), len(set(families)))

    def test_numbered_generalization_subjects_are_restricted_to_their_function(self):
        import cross_generalization_inputs as temporal_inputs
        for name, (_, allowed) in EXPECTED.items():
            allowed = tuple(family for family in allowed if family != 'session_legacy')
            module = load_script(ROOT / self.layout.PROFILES[name]["generalization_subject"])
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = module.main(["--list-conditions"])
            rows = [line.split("\t") for line in output.getvalue().splitlines() if line.strip()]
            self.assertEqual(code, 0)
            self.assertEqual({row[0] for row in rows}, set(allowed))
            self.assertEqual(len(rows), len(temporal_inputs.condition_catalog(allowed)))
            wrong = next(family for family in temporal_inputs.FAMILIES if family not in allowed)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                module.main(["--families", wrong, "--list-conditions"])

    def test_generators_are_independent_and_generated_jobs_are_runnable(self):
        with tempfile.TemporaryDirectory() as temp:
            import temporal_jobs
            with self.assertRaises(ValueError):
                temporal_jobs.generate_subject_bundle(["sub79"], Path(temp) / "unbound")
            for name, (_, allowed) in EXPECTED.items():
                allowed = tuple(family for family in allowed if family != 'session_legacy')
                module = load_script(ROOT / self.layout.PROFILES[name]["generalization_generator"])
                output = module.generate_subject_bundle(["sub79"], Path(temp) / name)
                self.assertEqual(len(list(output.glob("decode_*.py"))), len(allowed))
                self.assertTrue((output / "run_all_ssh.sh").is_file())
                for dependency in module.dependencies:
                    self.assertEqual((output / dependency.name).read_bytes(), dependency.read_bytes())
                for path in output.glob("decode_*.py"):
                    compiled = load_script(path)
                    captured = io.StringIO()
                    with contextlib.redirect_stdout(captured):
                        self.assertEqual(compiled.main(["--list-conditions"]), 0)
                    self.assertEqual(len({line.split("\t")[0] for line in captured.getvalue().splitlines()}), 1)
                wrong = "gateabs2" if "gateabs2" not in allowed else "standard"
                with self.assertRaises(ValueError):
                    module.generate_subject_bundle(["sub79"], Path(temp) / (name + "_bad"), [wrong])

    def test_group_entries_use_their_own_families_and_summary(self):
        import cross_generalization_group as temporal_group
        for name, (_, allowed) in EXPECTED.items():
            allowed = tuple(family for family in allowed if family != 'session_legacy')
            module = load_script(ROOT / self.layout.PROFILES[name]["generalization_group"])
            with patch.object(temporal_group, "run_group", return_value={"summary": [], "exit_code": 0}) as run:
                self.assertEqual(module.main([]), 0)
            self.assertEqual(tuple(run.call_args.kwargs["families"]), allowed)
            self.assertEqual(run.call_args.kwargs["summary_name"], name)

    def test_all_workflow_lists_only_nine_standard_conditions_and_rejects_legacy_family(self):
        subject = load_script(ROOT / '5.0.single_subject_generalization_all.py')
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            self.assertEqual(subject.main(['--list-conditions']), 0)
        rows = [line.split('\t') for line in captured.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(rows), 9)
        self.assertEqual({row[0] for row in rows}, {'standard'})
        self.assertEqual({row[1] for row in rows}, {
            '%s_to_%s_%s_all_all' % (left, right, target)
            for left, right in (('s1','r1'),('s1','s2'),('r1','s2'))
            for target in ('acc1','acc2','w1')})
        group = load_script(ROOT / '6.0.group_generalization_all_cluster.py')
        for module in (subject, group):
            with self.subTest(entry=module.__name__), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    module.main(['--families', 'sliding_all'])

    def test_original_result_source_identifiers_survive_file_renaming(self):
        import temporal_inputs
        expected = {"standard": "3.0.server_single_subject_decoding_all.py",
                    "session_compare": "8.0.server_single_subject_decoding_session_compare.py",
                    "confidence_conditioned": "10.0.single_subject_confidence_conditioned_auc.py",
                    "confidence_distance": "17.0.server_single_subject_sliding_confidence_distance.py",
                    "gateabs2": "19.0.decoding_sliding_gateabs2.py"}
        for family, historical_source in expected.items():
            self.assertEqual(temporal_inputs.condition_catalog([family])[0]["source"], historical_source)
        for path in temporal_inputs._SOURCE_FILES.values():
            self.assertTrue((ROOT / path).is_file(), path)

    def test_sliding_and_cross_lock_generators_are_separate(self):
        subject = load_script(ROOT / self.layout.PROFILES["all"]["sliding_subject"])
        with contextlib.redirect_stderr(io.StringIO()):
            for arguments in (["--analysis", "generalization"], ["--decode-method", "generalization"]):
                with self.assertRaises(SystemExit):
                    subject.build_arg_parser().parse_args(arguments)
        sliding = load_script(ROOT / self.layout.PROFILES["all"]["sliding_generator"])
        cross = load_script(ROOT / self.layout.CROSS_LOCK["all"]["generator"])
        with patch.object(sliding, "decode_method", "generalization"):
            with self.assertRaises(ValueError):
                list(sliding.iter_job_settings(["sub79"]))
        with tempfile.TemporaryDirectory() as temp:
            output = cross.generate_subject_bundle(["sub79"], Path(temp) / "cross")
            self.assertEqual(len(list(output.glob("decode_*.py"))), 9)
            expected = Path(temp) / "configured_cross_folder"
            with patch.object(cross, "scripts_folder", expected):
                self.assertEqual(cross.generate_subject_bundle(["sub79"]), expected)


class SessionCompareTargetsTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np = np
        self.module = load_script(ROOT / '8.0.group_sliding_session_compare_cluster.py')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.inputs = self.folder / 'input'
        self.outputs = self.folder / 'result'
        self.outputs.mkdir()
        self.category = ROOT.name[len('3.decoding_'):]
        self.expected = {f'{lock}_{target}_sliding'
                         for lock in ('s1', 'r1', 's2') for target in ('acc1', 'acc2', 'w1')}
        for lock_index, lock in enumerate(('s1', 'r1', 's2')):
            for target_index, target in enumerate(('acc1', 'acc2', 'w1')):
                for subject in ('sub18', 'sub19', 'sub20'):
                    for period in ('early', 'late'):
                        directory = self.inputs / subject / period
                        directory.mkdir(parents=True, exist_ok=True)
                        curve = np.full(3, .51 + .01 * target_index + .03 * lock_index
                                        + (.005 if period == 'late' else 0))
                        np.savez(directory / f'{subject}_{lock}_{target}_sliding_{period}_scores_{self.category}.npz',
                                 sub=subject, load_data=lock, decode_type=target, decode_method='sliding',
                                 session_set=period, scores_mean=curve, times=[-.1, 0, .1],
                                 baseline=[], crop=[-.5, .8], resample_hz=100,
                                 cv_description='shared test fixture', preprocessing_schema='test',
                                 label_definition='abs1 >= sub2.w1' if target == 'w1' else target)

    def invoke(self, arguments=(), failed_condition=None):
        self.seen = {}

        def analyze(condition, info, group=None):
            if condition == failed_condition:
                raise RuntimeError('deliberate condition failure')
            self.seen[condition] = group
            return {'condition': condition, 'n_subjects': len(group['subjects'])}

        with patch.object(self.module, 'RESULT_ROOT', self.outputs), \
                patch.object(self.module, 'FIGURE_ROOT', self.folder / 'figures'), \
                patch.object(self.module, 'analyze_condition', side_effect=analyze), \
                patch.object(sys, 'argv', ['8.0', '--input-root', str(self.inputs), *arguments]), \
                contextlib.redirect_stdout(io.StringIO()):
            return self.module.main()

    def test_session_compare_default_reads_all_nine_exact_target_pairs(self):
        code = self.invoke()
        self.assertEqual(set(self.seen), self.expected)
        for condition, group in self.seen.items():
            lock, target, _ = condition.split('_')
            expected = .51 + .01 * ('acc1', 'acc2', 'w1').index(target) + .03 * ('s1', 'r1', 's2').index(lock)
            self.np.testing.assert_allclose(group['early'], expected)
            self.np.testing.assert_allclose(group['late'], expected + .005)
            self.assertEqual(len(group['subjects']), 3)
            self.assertTrue((self.outputs / f'{condition}_summary_{self.category}.csv').is_file())
        self.assertEqual(code, 0)

    def test_session_compare_scalar_filters_select_only_requested_dimensions(self):
        for flags, expected in (
                (['--decode-type', 'acc2'], {f'{lock}_acc2_sliding' for lock in ('s1', 'r1', 's2')}),
                (['--load-data', 'r1'], {f'r1_{target}_sliding' for target in ('acc1', 'acc2', 'w1')}),
                (['--load-data', 's2', '--decode-type', 'w1'], {'s2_w1_sliding'})):
            with self.subTest(flags=flags):
                code = self.invoke(flags)
                self.assertEqual(set(self.seen), expected)
                self.assertEqual(code, 0)

    def test_session_compare_missing_acc2_pair_does_not_prevent_w1(self):
        for path in self.inputs.rglob(f'*_r1_acc2_sliding_*_scores_{self.category}.npz'):
            path.unlink()
        code = self.invoke()
        self.assertEqual(set(self.seen), self.expected - {'r1_acc2_sliding'})
        self.assertEqual(code, 1)
        import pandas as pd
        report = pd.read_csv(self.outputs / f'group_session_compare_standard_summary_{self.category}.csv')
        bad = report[report['condition'] == 'r1_acc2_sliding'].iloc[0]
        self.assertIn('No valid exact early/late', bad['error'])
        self.assertEqual(len(report), 9)

    def test_session_compare_condition_failure_is_reported_and_other_targets_continue(self):
        code = self.invoke(failed_condition='r1_acc2_sliding')
        self.assertEqual(set(self.seen), self.expected - {'r1_acc2_sliding'})
        self.assertEqual(code, 1)

    def test_session_compare_listing_does_not_read_results(self):
        for arguments, count in (([], 9), (['--decode-type', 'w1'], 3),
                                 (['--load-data', 's2', '--decode-type', 'acc'], 1)):
            output = io.StringIO()
            with patch.object(sys, 'argv', ['8.0', '--list-conditions', *arguments]), \
                    patch.object(self.module, 'load_standard_session_group', side_effect=AssertionError('must not load')), \
                    contextlib.redirect_stdout(output):
                self.assertEqual(self.module.main(), 0)
            self.assertEqual(len(output.getvalue().splitlines()), count)


if __name__ == "__main__":
    unittest.main()
