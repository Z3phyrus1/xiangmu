"""Protection of old outputs and agreement with the original decoding result."""
import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor
import io
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import channel_attribution_cli as cli
import utils


class AttributionCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.request = utils.resolve_decoding_request('sub1', 'r1', 'acc1', 'sliding')
        self.reference = dict(self.request, n_trials=10,
                             cv_description=cli.cv_description(),
                             times=np.array([-.1, 0., .1]),
                             scores_raw=np.full((100, 3), .6))

    def test_reference_compares_every_fold_and_selected_time(self):
        ref = cli.validate_reference(self.reference, self.request,
                                     self.reference['times'], n_trials=10)
        cli.assert_baseline_matches(np.full((100, 2), .6), ref, [0, 2])
        wrong = np.full((100, 2), .6)
        wrong[:2, 0] += [.1, -.1]  # Same mean is insufficient.
        with self.assertRaisesRegex(ValueError, 'AUC'):
            cli.assert_baseline_matches(wrong, ref, [0, 2])

    def test_reference_rejects_changed_data_and_preprocessing(self):
        for change in ({'n_trials': 9}, {'baseline': [0., .1]},
                       {'cv_description': 'old CV'}, {'label_definition': 'acc2'},
                       {'scores_raw': np.full((100, 3), np.nan)}):
            with self.subTest(change=list(change)):
                with self.assertRaises(ValueError):
                    cli.validate_reference(dict(self.reference, **change), self.request,
                                           self.reference['times'], n_trials=10)

    def test_output_cannot_overlap_existing_input_or_legacy_output_roots(self):
        source = self.root / 'scores'
        with self.assertRaisesRegex(ValueError, 'overlap'):
            cli.assert_safe_output_roots(source / 'new', self.root / 'fig', [source])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            cli.assert_safe_output_roots(self.root, self.root / 'fig', [source])
        cli.assert_safe_output_roots(self.root / 'new', self.root / 'fig', [source])

    def test_only_standard_nine_are_offered(self):
        parser = cli.build_arg_parser()
        self.assertEqual(cli.conditions(parser.parse_args([])), [('r1', 'acc1')])
        result = cli.conditions(parser.parse_args(['--all-conditions']))
        self.assertEqual(len(result), 9)
        self.assertEqual(set(result), {(lock, target) for lock in ('s1','r1','s2')
                                      for target in ('acc1','acc2','w1')})
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(['--decode-type', 'c'])

    def test_refreshed_subject_scores_cannot_use_stale_group_windows(self):
        selection = dict(subjects=['sub2', 'sub1'], data=np.array([[.7,.7,.7], [.6,.6,.6]]))
        cli._check_group_curve(np.full((100,3), .6), selection, 'sub1')
        with self.assertRaisesRegex(ValueError, '4.0'):
            cli._check_group_curve(np.full((100,3), .65), selection, 'sub1')

    def test_pending_or_changed_artifact_is_never_used_for_group(self):
        path = self.root / 'subject.npz'
        np.savez_compressed(path, subject='sub1', config_fingerprint='abc')
        status = dict(status='done', config_fingerprint='abc', artifact_sha256=cli.file_hash(path))
        self.assertEqual(str(cli.read_completed_subject(path, status, 'abc')['subject']), 'sub1')
        for changes in ({'status':'pending'}, {'config_fingerprint':'old'},
                        {'artifact_sha256':'old'}):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    cli.read_completed_subject(path, dict(status, **changes), 'abc')

    def test_parallel_subject_status_writes_use_unique_temporary_files(self):
        import json
        path = self.root / 'provenance.json'
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda number: cli._write_json(path, {'writer':number}), range(20)))
        with path.open(encoding='utf-8') as handle:
            self.assertIn(json.load(handle)['writer'], range(20))
        self.assertEqual(list(self.root.glob('*.tmp')), [])

    def test_no_significant_cluster_does_not_load_eeg(self):
        args = cli.build_arg_parser().parse_args(['--result-dir', str(self.root/'out'),
                                                '--figure-dir', str(self.root/'fig')])
        selection = dict(intervals=[], condition='r1_acc1_sliding', subjects=['sub1','sub2'],
                         times=np.array([0.]), alpha=.05)
        with patch.object(cli, 'load_selection', return_value=selection), \
                patch.object(cli.utils, 'load_selected_subject') as load:
            self.assertEqual(cli.run_condition(args, 'r1', 'acc1'), 'no_significant_clusters')
            load.assert_not_called()

    def test_subject_rerun_invalidates_previous_group_completion(self):
        import json
        args = cli.build_arg_parser().parse_args(['--stage','subject','--subject','sub1',
                   '--result-dir',str(self.root/'out'),'--figure-dir',str(self.root/'fig')])
        report = self.root/'out'/'r1_acc1_sliding'/('analysis_status_' + cli.CATEGORY + '.json')
        cli._write_json(report, dict(status='done',group_complete=True))
        selection = dict(condition='r1_acc1_sliding',subjects=['sub1','sub2'],
                         times=np.array([0.]),intervals=[dict(cluster_index=0,cluster_p=.01,tmin=0.,tmax=0.)])
        with patch.object(cli,'load_selection',return_value=selection), \
                patch.object(cli,'_configuration',return_value=({},'new-config')), \
                patch.object(cli,'_run_subject'):
            self.assertEqual(cli.run_condition(args,'r1','acc1'),'done')
        with report.open(encoding='utf-8') as handle:
            status = json.load(handle)
        self.assertEqual(status['status'],'stale')
        self.assertFalse(status['group_complete'])

    def test_31_entry_dispatches_opt_in_without_changing_legacy_parser(self):
        spec = importlib.util.spec_from_file_location('pattern31_cli', ROOT/'31.0.group_pattern_topomaps.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch.object(sys, 'argv', ['31.0','--channel-analysis','--stage','group']), \
                patch.object(cli, 'main', return_value=0) as run:
            self.assertEqual(module.main(), 0)
        run.assert_called_once()
        self.assertIsNone(module.build_arg_parser().parse_args([]).tmin)


if __name__ == '__main__':
    unittest.main()
