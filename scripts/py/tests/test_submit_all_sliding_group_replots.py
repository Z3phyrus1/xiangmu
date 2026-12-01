"""Exercise the complete group replot scheduler using local Slurm stubs."""
import argparse
import ast
import csv
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[3]
ENTRY = ROOT / 'scripts/py/submit_all_sliding_group_replots.sh'
BASH = Path('D:/Git/bin/bash.exe') if os.name == 'nt' else Path('/bin/bash')
LEGACY = (
    '5.0.group_sliding_permutation_cluster.py',
    '9.0.group_session_compare_permutation_cluster.py',
    '11.0.group_confidence_conditioned_auc_paired_ttest.py',
    '18.0.group_sliding_confidence_distance_cluster.py',
    '20.0.group_sliding_gateabs2_permutation_cluster.py',
    '22.0.group_idi_c_regression_R2_score.py',
    '23.0.group_idi_c_regression_explained_variance_score.py',
    '25.0.group_dot_line_cross_decoding_cluster.py',
)
SINGLE = (
    '4.0.group_sliding_all_cluster.py',
    '8.0.group_sliding_session_compare_cluster.py',
    '12.0.group_sliding_confidence_conditioned_paired_ttest.py',
    '16.0.group_sliding_confidence_distance_cluster.py',
    '20.0.group_sliding_gateabs2_cluster.py',
    '24.0.group_sliding_confidence_by_difficulty_cluster.py',
    '33.0.group_idi_c_regression_R2_score.py',
    '34.0.group_idi_c_regression_explained_variance_score.py',
    '39.0.group_dot_line_cross_decoding_cluster.py',
    '43.0.group_dot_line_within_decoding_cluster.py',
)
JOINT = (
    '4.1.group_sliding_all_category_comparison.py',
    '8.1.group_sliding_session_compare_category_comparison.py',
    '12.1.group_sliding_confidence_conditioned_category_comparison.py',
    '16.1.group_sliding_confidence_distance_category_comparison.py',
    '20.1.group_sliding_gateabs2_category_comparison.py',
    '24.1.group_sliding_confidence_by_difficulty_category_comparison.py',
    '39.1.group_dot_line_cross_decoding_category_comparison.py',
    '43.1.group_dot_line_within_decoding_category_comparison.py',
)


def posix(path):
    value = Path(path).resolve().as_posix()
    return '/' + value[0].lower() + value[2:] if os.name == 'nt' else value


def native(value):
    if os.name == 'nt' and value.startswith('/') and value[2:3] == '/':
        return Path(value[1].upper() + ':' + value[2:])
    return Path(value)


@unittest.skipUnless(BASH.is_file(), 'Bash is needed for scheduler integration tests')
class AllSlidingGroupReplotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='all sliding mock ')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.base = self.root / 'scripts/py'
        self.bin = self.root / 'mock bin'
        self.bin.mkdir()
        for category, names in [('discrete', SINGLE)]:
            folder = self.base / ('3.decoding' if category == 'legacy' else '3.decoding_' + category)
            folder.mkdir(parents=True)
            for name in names:
                (folder / name).touch()
            for metric in ('R2_score', 'explained_variance_score'):
                self.touch(self.cache(category, metric))
        self.touch(self.base / 'replot_additional_sliding_groups.py')
        self.stub('squeue', '''#!/bin/bash
printf '%s\\n' "$*" >> "$GROUP_REPLOT_ROOT/queue_calls.txt"
if [[ "${MOCK_QUEUE_FAIL:-}" == 1 && "$*" == *' -j '* ]]; then exit 8; fi
if [[ "${MOCK_ACTIVE:-}" != '' && "$*" != *' -j '* ]]; then
    printf '912|%s\\n' "$MOCK_ACTIVE"
fi
''')
        self.stub('sbatch', '''#!/bin/bash
printf '%s\\n' "$@" > "$GROUP_REPLOT_ROOT/sbatch_args.txt"
[[ "${MOCK_SBATCH_FAIL:-}" != 1 ]] || exit 9
if [[ "${MOCK_BAD_ID:-}" == 1 ]]; then printf 'bad id\\n'; else printf '12345;cluster\\n'; fi
''')
        self.python = self.stub('fake python', '''#!/bin/bash
index=0
while [[ -e "$GROUP_REPLOT_ROOT/python_call_$index.txt" ]]; do index=$((index+1)); done
printf '%s\\n' "$@" > "$GROUP_REPLOT_ROOT/python_call_$index.txt"
if [[ "${MOCK_PYTHON_FAIL:-}" != '' && "$*" == *"$MOCK_PYTHON_FAIL"* ]]; then exit 7; fi
''')
        self.conda_sh = self.stub('conda profile.sh', 'conda() { :; }\n')

    def touch(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    def stub(self, name, content):
        path = self.bin / name
        path.write_text(content, encoding='utf-8', newline='\n')
        path.chmod(0o755)
        return path

    def cache(self, category, metric):
        if category == 'legacy':
            return self.root / 'results/idi_c' / ('group_' + metric) / f'group_idi_c_{metric}_results.npz'
        return (self.root / 'results' / ('idi_c_' + category) / ('group_joint_bins_' + metric)
                / f'group_idi_c_joint_bins_{metric}_results_{category}.npz')

    def shell(self, command, **variables):
        values = dict(USER='fixture', GROUP_REPLOT_ROOT=posix(self.root),
                      GROUP_REPLOT_PYTHON=posix(self.python),
                      GROUP_REPLOT_CONDA_SH=posix(self.conda_sh),
                      GROUP_REPLOT_CONDA_ENV=posix(self.root / 'absolute conda environment'))
        values.update(variables)
        prefix = ''.join('export ' + k + '=' + shlex.quote(str(v)) + '; ' for k, v in values.items())
        prefix += 'export PATH=' + shlex.quote(posix(self.bin)) + ':$PATH; '
        return subprocess.run([str(BASH), '-c', prefix + command], capture_output=True,
                              text=True, encoding='utf-8', errors='replace', timeout=60)

    def submit(self, args='', **variables):
        result = self.shell('bash ' + shlex.quote(posix(ENTRY)) + ' ' + args, **variables)
        return result

    def run_dir(self, result=None):
        if result is not None:
            for line in result.stdout.splitlines():
                if line.startswith('Run directory: '):
                    return native(line[len('Run directory: '):])
        return native((self.base / 'latest_all_sliding_group_replot_run.txt').read_text().strip())

    def rows(self, run):
        with (run / 'task_index.tsv').open(encoding='utf-8', newline='') as handle:
            return list(csv.DictReader(handle, delimiter='\t'))

    def worker(self, run, row, **variables):
        command = ('export SLURM_ARRAY_TASK_ID=' + str(row['index']) + '; bash '
                   + shlex.quote(posix(run / 'run_groups.sh')) + ' ' + shlex.quote(posix(run)))
        return self.shell(command, **variables)

    def calls(self):
        calls = [p.read_text().splitlines() for p in sorted(self.root.glob('python_call_*.txt'),
                                                          key=lambda p: int(p.stem.split('_')[-1]))]
        return [call for call in calls if call and call[0] == '-u']

    def test_plot_preflight_failure_prevents_submission(self):
        result = self.submit(MOCK_PYTHON_FAIL='check_sliding_group_plot_style.py')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root/'sbatch_args.txt').exists())
        self.assertFalse((self.base/'latest_all_sliding_group_replot_run.txt').exists())

    def test_default_manifest_selects_ten_discrete_entries_without_comparison_duplicates(self):
        result = self.submit('--dry-run')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        run = self.run_dir(result)
        rows = self.rows(run)
        self.assertEqual(len(rows), 10)
        self.assertEqual({r['category'] for r in rows}, {'discrete'})
        self.assertEqual({Path(r['script']).name for r in rows}, set(SINGLE))
        self.assertTrue(all(r['status'] == 'READY' for r in rows))
        self.assertNotIn('category_comparison', (run / 'tasks.txt').read_text())
        self.assertNotIn('nondiscrete', (run / 'tasks.txt').read_text())
        self.assertEqual((run / 'tasks.txt').read_text().count('--legacy-all'), 2)
        self.assertFalse((self.root / 'sbatch_args.txt').exists())
        self.assertFalse((self.root / 'queue_calls.txt').exists())
        self.assertFalse((self.base / 'latest_all_sliding_group_replot_run.txt').exists())

    def test_submit_preserves_space_paths_concurrency_and_job_pointer(self):
        result = self.submit('--max-concurrent 2')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        run = self.run_dir()
        args = (self.root / 'sbatch_args.txt').read_text().splitlines()
        self.assertIn('--array=0-9%2', args)
        self.assertIn('--chdir=' + posix(run), args)
        self.assertIn(posix(run / 'run_groups.sh'), args)
        self.assertEqual((run / 'job_id.txt').read_text().strip(), '12345')
        self.assertIn('-j 12345', (self.root / 'queue_calls.txt').read_text())
        self.assertNotIn('sacct', (run / 'run_groups.sh').read_text())

    def test_positive_integer_concurrency_is_required(self):
        for value in ('0', '-1', 'x', '1.5'):
            with self.subTest(value=value):
                result = self.submit('--max-concurrent ' + value)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('positive integer', result.stderr)
        self.assertFalse((self.root / 'sbatch_args.txt').exists())

    def test_active_plot_job_blocks_but_single_subject_job_does_not(self):
        result = self.submit(MOCK_ACTIVE='group-replot-v3')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('active group replot', result.stderr)
        self.assertFalse((self.root / 'sbatch_args.txt').exists())
        result = self.submit(MOCK_ACTIVE='dl-within-single')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_regression_missing_cache_skips_without_blocking_and_fallback_is_used(self):
        self.cache('discrete', 'R2_score').unlink()
        fallback = self.touch(self.root / 'results/idi_c_discrete/group/group_idi_c_cv_results.npz')
        self.cache('discrete', 'explained_variance_score').unlink()
        result = self.submit('--dry-run')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        rows = self.rows(self.run_dir(result))
        reused = next(r for r in rows if '33.0.' in r['script'])
        self.assertEqual(reused['cache'], posix(fallback))
        self.assertTrue(all(r['category'] == 'discrete' for r in rows))

    def test_session_worker_keeps_discrete_default_batch_and_internal_comparisons(self):
        result = self.submit('--dry-run')
        run = self.run_dir(result)
        row = next(r for r in self.rows(run) if r['mode'] == 'session_standard')
        done = self.worker(run, row)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(self.calls(), [
            ['-u', row['script'], '--decode-method', 'sliding'],
            ['-u', row['script'], '--legacy-all']])
        self.assertTrue((run / 'markers' / (row['index'] + '.DONE')).exists())

    def test_worker_never_refits_when_cache_disappears_and_reports_failures(self):
        result = self.submit('--dry-run')
        run = self.run_dir(result)
        rows = self.rows(run)
        regression = next(r for r in rows if r['category'] == 'discrete' and r['mode'] == 'regression')
        native(regression['cache']).unlink()
        done = self.worker(run, regression)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn('SKIP', done.stdout)
        self.assertEqual(self.calls(), [])
        self.assertTrue((run / 'markers' / (regression['index'] + '.SKIP')).exists())
        row = next(r for r in rows if r['category'] == 'discrete' and r['mode'] == 'plain')
        failed = self.worker(run, row, MOCK_PYTHON_FAIL=Path(row['script']).name)
        self.assertEqual(failed.returncode, 7, failed.stdout + failed.stderr)
        self.assertTrue((run / 'markers' / (row['index'] + '.ERROR')).exists())
        self.assertEqual((run / 'markers' / (row['index'] + '.exit_code')).read_text().strip(), '7')

    def test_actual_regression_worker_preserves_cache_argument_and_source_namespace(self):
        result = self.submit('--dry-run')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        run = self.run_dir(result)
        row = next(r for r in self.rows(run) if r['category'] == 'discrete' and r['mode'] == 'regression')
        done = self.worker(run, row)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        args = self.calls()[0]
        self.assertEqual(args[:2], ['-u', row['script']])
        self.assertEqual(args[args.index('--predictions-npz') + 1], row['cache'])
        self.assertNotIn('--figure-dir', args)
        self.assertNotIn('', args)
        self.assertIn('OUTCOMES', done.stdout)

    def test_legacy_bundle_worker_uses_the_distinct_branch(self):
        result = self.submit('--dry-run')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        run = self.run_dir(result)
        row = next(r for r in self.rows(run) if r['category'] == 'discrete' and r['mode'] == 'all_standard')
        done = self.worker(run, row)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(len(self.calls()), 2)
        self.assertEqual(self.calls()[1], ['-u', row['script'], '--legacy-all'])

    def test_real_session_parsers_accept_dispatch_and_category_defaults_cover_nine(self):
        result = self.submit('--dry-run')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        run = self.run_dir(result)
        for row in self.rows(run):
            if row['mode'] != 'session_standard':
                continue
            actual = ROOT / 'scripts/py' / Path(row['script']).parent.name / Path(row['script']).name
            tree = ast.parse(actual.read_text(encoding='utf-8-sig'))
            function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'build_arg_parser')
            defaults = {}
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ('load_data', 'decode_type', 'decode_method') for t in node.targets):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            defaults[target.id] = ast.literal_eval(node.value)
            namespace = dict(argparse=argparse, Path=Path, INPUT_ROOT=Path('/fixture'),
                             CS=SimpleNamespace(LOCK_CONFIGS=dict.fromkeys(('s1', 'r1', 's2')),
                                                VALID_DECODE_TYPES=('acc', 'acc1', 'acc2', 'w1'),
                                                VALID_DECODE_METHODS=('sliding',)), **defaults)
            exec(compile(ast.Module(body=[function], type_ignores=[]), str(actual), 'exec'), namespace)
            parser = namespace['build_arg_parser']()
            before = len(self.calls())
            done = self.worker(run, row)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            calls = self.calls()[before:]
            for call in calls:
                parser.parse_args(call[2:])
            if row['category'] != 'legacy':
                self.assertEqual(set(defaults['load_data']), {'s1', 'r1', 's2'})
                self.assertEqual(set(defaults['decode_type']), {'acc1', 'acc2', 'w1'})
                self.assertEqual(len(defaults['load_data']) * len(defaults['decode_type']), 9)
                self.assertEqual(len(calls), 2)

    def test_failed_standard_still_runs_legacy_branch_before_error_marker(self):
        result = self.submit('--dry-run')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        run = self.run_dir(result)
        row = next(r for r in self.rows(run) if r['category'] == 'discrete' and r['mode'] == 'all_standard')
        done = self.worker(run, row, MOCK_PYTHON_FAIL='--load-data')
        self.assertEqual(done.returncode, 7, done.stdout + done.stderr)
        self.assertEqual(len(self.calls()), 2)
        self.assertEqual(self.calls()[-1], ['-u', row['script'], '--legacy-all'])
        self.assertTrue((run / 'markers' / (row['index'] + '.ERROR')).exists())

    def test_optional_groups_are_discrete_cache_only(self):
        self.touch(self.root / 'results/group_dot_line_loso_discrete/s1_w1_dot_to_line_sliding_loso/group.npz')
        self.touch(self.root / 'results/group_behavior_difficulty_nondiscrete/hash/s1_acc1_behavior_difficulty/group.npz')
        result = self.submit('--dry-run')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        run = self.run_dir(result)
        rows = self.rows(run)
        self.assertEqual(len(rows), 11)
        additional = [r for r in rows if r['mode'].startswith('cache_')]
        self.assertEqual([r['mode'] for r in additional], ['cache_loso'])
        self.assertTrue(all(r['category'] == 'discrete' for r in rows))
        self.assertIn('no cached group.npz', (run / 'skips.tsv').read_text())
        done = self.worker(run, additional[0])
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn('--family', self.calls()[-1])
        self.assertTrue(self.calls()[-1][1].endswith('replot_additional_sliding_groups.py'))
        self.assertNotIn('45.0.', '\n'.join(self.calls()[-1]))
        self.assertNotIn('47.0.', '\n'.join(self.calls()[-1]))

    def test_failed_submission_keeps_previous_success_pointer(self):
        pointer = self.base / 'latest_all_sliding_group_replot_run.txt'
        for variable in ('MOCK_SBATCH_FAIL', 'MOCK_BAD_ID'):
            with self.subTest(variable=variable):
                pointer.write_text('previous successful run')
                result = self.submit(**{variable: '1'})
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(pointer.read_text(), 'previous successful run')

    def test_post_submission_queue_failure_keeps_job_and_pointer(self):
        result = self.submit(MOCK_QUEUE_FAIL='1')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual((self.run_dir() / 'job_id.txt').read_text().strip(), '12345')
        self.assertIn('Submitted successfully; queue query failed', result.stderr)

    def test_worker_conda_activation_precedes_nounset_and_files_are_lf(self):
        result = self.submit('--dry-run')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        worker = (self.run_dir(result) / 'run_groups.sh').read_text()
        self.assertLess(worker.index('conda activate'), worker.index('set -u'))
        self.assertTrue(worker.startswith('#!/bin/bash -l\n'))
        self.assertNotIn('PYTHONNOUSERSITE', worker)
        self.assertNotIn('sacct', worker)
        self.assertNotIn(b'\r\n', ENTRY.read_bytes())


if __name__ == '__main__':
    unittest.main(verbosity=2)
