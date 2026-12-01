"""Exercise the R1/S2 launcher locally with the real generator and Slurm doubles."""
import os
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[3]
ENTRY = REPO / 'scripts/py/submit_r1_s2_dot_line_slurm.sh'
BASH = Path('D:/Git/bin/bash.exe') if os.name == 'nt' else Path('/bin/bash')
GENERATOR_NAME = '48.1.generate_jobs_r1_s2_dot_line.py'
CORE_NAME = '48.0.single_subject_r1_s2_dot_line.py'
GROUP_NAME = '49.0.group_r1_s2_dot_line_cluster.py'
RUNTIME_NAMES = (GROUP_NAME, CORE_NAME,
                 '38.0.single_subject_dot_line_cross_decoding.py',
                 'temporal_group.py', 'common_settings.py', 'utils.py', 'eeg_baseline.py')


def posix(path):
    value = Path(path).resolve().as_posix()
    return '/' + value[0].lower() + value[2:] if os.name == 'nt' else value


def native(value):
    if os.name == 'nt' and value.startswith('/') and value[2:3] == '/':
        value = value[1].upper() + ':' + value[2:]
    return Path(value)


def write_lf(path, content):
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(content)


CORE = '''from pathlib import Path
import os
import sys
CATEGORY = 'discrete'
sub = 'sub00'
n_jobs = 4
n_splits = 100
test_size = .2
random_state = 12345
c_value = 1.0
max_iter = 3000
PROJECT_ROOT = Path('.')
if '--help' in sys.argv:
    print('fixture decoder help')
else:
    with (PROJECT_ROOT / 'dispatch.txt').open('a') as stream:
        stream.write('single:' + sub + ':' + str(n_jobs) + '\\n')
    raise SystemExit(int(os.environ.get('MOCK_TASK_EXIT', '0')))
'''


GROUP = '''import argparse
import json
import os
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument('--project-root', type=Path, required=True)
parser.add_argument('--cohort', type=Path, required=True)
args = parser.parse_args()
names = json.loads(args.cohort.read_text())
with (args.project_root / 'dispatch.txt').open('a') as stream:
    stream.write('group:' + ','.join(names) + '\\n')
raise SystemExit(int(os.environ.get('MOCK_GROUP_EXIT', '0')))
'''


@unittest.skipUnless(BASH.is_file(), 'Bash required for scheduler integration tests')
class R1S2DotLineSlurmTests(unittest.TestCase):
    def setUp(self):
        (REPO / 'tmp').mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix='r1 s2 slurm ', dir=REPO / 'tmp')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.base = self.root / 'scripts/py'
        self.code = self.base / '3.decoding_discrete'
        self.code.mkdir(parents=True)
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        for subject in ('sub18', 'sub19'):
            folder = self.root / 'data/clean_discrete' / subject
            folder.mkdir(parents=True)
            for name in ('clean_epochs_response1_ICA_fixture.fif',
                         'clean_epochs_task2_ICA_fixture.fif'):
                (folder / name).touch()
        # A complete retired category must never become an R1/S2 job.
        folder = self.root / 'data/clean_nondiscrete/sub28'
        folder.mkdir(parents=True)
        for name in ('clean_epochs_response1_ICA_fixture.fif',
                     'clean_epochs_task2_ICA_fixture.fif'):
            (folder / name).touch()
        conda = self.write_stub('conda.sh', '''conda() { return 0; }
python3() { "$MOCK_ACTUAL_PYTHON" "$@"; }
''')
        generator = (REPO / 'scripts/py/3.decoding_discrete' / GENERATOR_NAME).read_text(
            encoding='utf-8-sig')
        generator = generator.replace(
            "conda_setup = '/home/ChenQi_13/miniconda3/etc/profile.d/conda.sh'",
            'conda_setup = ' + repr(posix(conda)))
        write_lf(self.code / GENERATOR_NAME, generator)
        write_lf(self.code / CORE_NAME, CORE)
        write_lf(self.code / GROUP_NAME, GROUP)
        for name in RUNTIME_NAMES[2:]:
            write_lf(self.code / name, '# frozen fixture dependency\n')
        self.write_stub('squeue', '''#!/bin/bash
printf '%s\\t' "$@" >> "$R1_S2_ROOT/squeue_calls.txt"
printf '\\n' >> "$R1_S2_ROOT/squeue_calls.txt"
if [[ "${MOCK_MODE:-}" == queue_failure ]]; then exit 9; fi
if [[ "${MOCK_MODE:-}" == active ]]; then
    printf '100|%s\\n' "${MOCK_ACTIVE_NAME:-r1s2-dl-single}"
fi
''')
        self.write_stub('sbatch', '''#!/bin/bash
printf '%s\\t' "$@" >> "$R1_S2_ROOT/sbatch_calls.txt"
printf '\\n' >> "$R1_S2_ROOT/sbatch_calls.txt"
count=$(wc -l < "$R1_S2_ROOT/sbatch_calls.txt")
if [[ "$count" -eq 2 && -f "$R1_S2_ROOT/scripts/py/latest_r1_s2_dot_line_run.txt" ]]; then
    cp "$R1_S2_ROOT/scripts/py/latest_r1_s2_dot_line_run.txt" "$R1_S2_ROOT/group_saw_pointer.txt"
    run=$(cat "$R1_S2_ROOT/group_saw_pointer.txt")
    cat "$run/single_job_id.txt" > "$R1_S2_ROOT/group_saw_single_id.txt"
fi
if [[ "${MOCK_MODE:-}" == group_failure && "$count" -eq 2 ]]; then
    printf 'fixture group submission failure\\n' >&2; exit 9
fi
if [[ "${MOCK_MODE:-}" == bad_single_id && "$count" -eq 1 ]]; then
    printf 'not-a-job-id\\n'; exit 0
fi
printf '%s;cluster\\n' "$((7000 + count))"
''')
        self.python = self.write_stub('mock_python', '''#!/bin/bash
printf '%s\\t' "$@" >> "$R1_S2_ROOT/python_calls.txt"
printf '\\n' >> "$R1_S2_ROOT/python_calls.txt"
# The scientific environment check is independently smoke-tested; importing
# the complete EEG stack for every scheduler fixture is slow on Windows.
if [[ "${1:-}" == -c && "${2:-}" == *GeneralizingEstimator* ]]; then
    printf 'fixture scientific runtime preflight\\n'; exit "${MOCK_RUNTIME_EXIT:-0}"
fi
exec "$MOCK_ACTUAL_PYTHON" "$@"
''')

    def write_stub(self, name, content):
        path = self.bin / name
        write_lf(path, content)
        path.chmod(0o755)
        return path

    def run_bash(self, command, **variables):
        values = dict(USER='fixture', R1_S2_ROOT=posix(self.root),
                      R1_S2_PYTHON=posix(self.python),
                      MOCK_ACTUAL_PYTHON=posix(sys.executable))
        values.update(variables)
        exports = ' '.join('export ' + key + '=' + shlex.quote(str(value)) + ';'
                           for key, value in values.items())
        prefix = exports + ' export PATH=' + shlex.quote(posix(self.bin)) + ':$PATH; '
        return subprocess.run([str(BASH), '-c', prefix + command], capture_output=True,
                              text=True, encoding='utf-8', errors='replace', timeout=40)

    def submit(self, arguments='', **variables):
        return self.run_bash('bash ' + shlex.quote(posix(ENTRY)) + ' ' + arguments,
                             **variables)

    def run_dir(self):
        pointer = self.base / 'latest_r1_s2_dot_line_run.txt'
        self.assertTrue(pointer.is_file(), 'A submitted array must remain discoverable')
        return native(pointer.read_text().strip())

    def assert_success(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def assert_no_submission(self):
        self.assertFalse((self.root / 'sbatch_calls.txt').exists())

    def dispatch_worker(self, run, stage, **variables):
        # Slurm runs a spool copy from an unrelated working directory.
        spool = self.root / ('spooled_' + stage + '.sh')
        shutil.copyfile(run / ('run_' + stage + '.sh'), spool)
        return self.run_bash('cd /; unset SLURM_SUBMIT_DIR; bash ' + shlex.quote(posix(spool)),
                             SLURM_JOB_ID='9000', **variables)

    def test_help_needs_no_scheduler_or_eeg_data(self):
        result = self.submit('--help', R1_S2_ROOT=posix(self.root / 'missing'))
        self.assert_success(result)
        self.assertIn('--subjects', result.stdout)
        self.assert_no_submission()

    def test_one_job_per_discrete_subject_with_resources_and_afterok_dependency(self):
        self.assert_success(self.submit())
        run = self.run_dir()
        self.assertTrue(run.name.startswith('r1_s2_dot_line_run_'))
        names = json.loads((run / 'bundle/subjects.json').read_text())
        self.assertEqual(names, ['sub18', 'sub19'])
        jobs = (run / 'bundle/jobs.txt').read_text().splitlines()
        self.assertEqual(len(jobs), 2)
        self.assertTrue(all('nondiscrete' not in name for name in jobs))
        self.assertEqual(len(list((run / 'bundle').glob('decode_*.py'))), 2)
        calls = (self.root / 'sbatch_calls.txt').read_text().splitlines()
        self.assertEqual(len(calls), 2)
        for wanted in ('--job-name=r1s2-dl-single', '--array=0-1%4',
                       '--cpus-per-task=4', '--mem-per-cpu=5G',
                       '--time=100:00:00', '--account=ChenQi_13'):
            self.assertIn(wanted, calls[0])
        for wanted in ('--job-name=r1s2-dl-group', '--dependency=afterok:7001',
                       '--cpus-per-task=1', '--mem=16G'):
            self.assertIn(wanted, calls[1])
        self.assertNotIn('--array=', calls[1])
        for log in ('single_%A_%a.out', 'single_%A_%a.err'):
            self.assertIn(log, calls[0])
        for log in ('group_%j.out', 'group_%j.err'):
            self.assertIn(log, calls[1])
        self.assertEqual((run / 'single_job_id.txt').read_text().strip(), '7001')
        self.assertEqual((run / 'group_job_id.txt').read_text().strip(), '7002')
        self.assertIn('single=7001', (run / 'job_ids.txt').read_text())
        self.assertIn('group=7002', (run / 'job_ids.txt').read_text())
        for name in RUNTIME_NAMES:
            self.assertTrue((run / 'runtime' / name).is_file(), name)

    def test_subject_selection_and_cpu_parallel_overrides_reach_the_bundle(self):
        self.assert_success(self.submit('--subjects sub19', R1_S2_CPUS='6', R1_S2_PARALLEL='2'))
        run = self.run_dir()
        self.assertEqual(json.loads((run / 'bundle/subjects.json').read_text()), ['sub19'])
        calls = (self.root / 'sbatch_calls.txt').read_text().splitlines()
        self.assertIn('--array=0-0%2', calls[0])
        self.assertIn('--cpus-per-task=6', calls[0])
        generated = next((run / 'bundle').glob('decode_*.py')).read_text()
        self.assertIn('n_jobs = 6\n', generated)

    def test_each_submission_gets_a_new_bundle_without_overwriting_the_previous_run(self):
        self.assert_success(self.submit('--subjects sub18'))
        first = self.run_dir()
        source = next((first / 'bundle').glob('decode_*.py'))
        previous = source.read_bytes()
        self.assert_success(self.submit('--subjects sub19'))
        second = self.run_dir()
        self.assertNotEqual(first, second)
        self.assertEqual(source.read_bytes(), previous)
        self.assertEqual(json.loads((first / 'bundle/subjects.json').read_text()), ['sub18'])
        self.assertEqual(json.loads((second / 'bundle/subjects.json').read_text()), ['sub19'])

    def test_only_exact_r1s2_job_names_block_submission(self):
        for name in ('r1s2-dl-single', 'r1s2-dl-group'):
            with self.subTest(name=name):
                result = self.submit(MOCK_MODE='active', MOCK_ACTIVE_NAME=name)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assert_no_submission()
                self.assertFalse(any(self.base.glob('r1_s2_dot_line_run_*/bundle/jobs.txt')))
        self.assert_success(self.submit(MOCK_MODE='active', MOCK_ACTIVE_NAME='other-r1s2-dl-single'))

    def test_failed_queue_preflight_stops_before_bundle_generation_or_submission(self):
        result = self.submit(MOCK_MODE='queue_failure')
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_no_submission()
        self.assertFalse(any(self.base.glob('r1_s2_dot_line_run_*/bundle/jobs.txt')))

    def test_unavailable_scientific_runtime_stops_before_submission(self):
        result = self.submit(MOCK_RUNTIME_EXIT='8')
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_no_submission()
        self.assertFalse(any(self.base.glob('r1_s2_dot_line_run_*/bundle/jobs.txt')))

    def test_invalid_resources_are_rejected_before_submission(self):
        for key in ('R1_S2_CPUS', 'R1_S2_PARALLEL'):
            for value in ('0', '-1', '1.5', 'bad'):
                with self.subTest(key=key, value=value):
                    result = self.submit(**{key: value})
                    self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assert_no_submission()

    def test_no_complete_subjects_never_submits_an_empty_array(self):
        for path in (self.root / 'data/clean_discrete').rglob('*.fif'):
            path.unlink()
        result = self.submit()
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_no_submission()
        self.assertFalse((self.base / 'latest_r1_s2_dot_line_run.txt').exists())

    def test_failed_group_submission_keeps_the_live_single_job_record(self):
        result = self.submit(MOCK_MODE='group_failure')
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        run = self.run_dir()
        self.assertEqual((run / 'single_job_id.txt').read_text().strip(), '7001')
        self.assertIn('single=7001', (run / 'job_ids.txt').read_text())
        self.assertNotIn('group=', (run / 'job_ids.txt').read_text())
        self.assertFalse((run / 'group_job_id.txt').exists())
        self.assertEqual(native((self.root / 'group_saw_pointer.txt').read_text().strip()), run)
        self.assertEqual((self.root / 'group_saw_single_id.txt').read_text().strip(), '7001')

    def test_invalid_single_job_id_cannot_create_a_dependency_or_latest_pointer(self):
        result = self.submit(MOCK_MODE='bad_single_id')
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len((self.root / 'sbatch_calls.txt').read_text().splitlines()), 1)
        self.assertFalse((self.base / 'latest_r1_s2_dot_line_run.txt').exists())

    def test_array_index_dispatch_and_single_failure_markers_preserve_exit_status(self):
        self.assert_success(self.submit())
        run = self.run_dir()
        self.assert_success(self.dispatch_worker(run, 'single', SLURM_ARRAY_TASK_ID='1'))
        self.assertEqual((self.root / 'dispatch.txt').read_text().splitlines(), ['single:sub19:4'])
        self.assertTrue((run / 'markers/single_1.done').is_file())
        self.assertFalse((run / 'markers/single_1.failed').exists())
        failed = self.dispatch_worker(run, 'single', SLURM_ARRAY_TASK_ID='0', MOCK_TASK_EXIT='7')
        self.assertEqual(failed.returncode, 7, failed.stdout + failed.stderr)
        self.assertTrue((run / 'markers/single_0.failed').is_file())
        self.assertFalse((run / 'markers/single_0.done').exists())

    def test_single_worker_uses_configured_python_without_the_generated_conda_setup(self):
        self.assert_success(self.submit('--subjects sub18'))
        run = self.run_dir()
        (self.bin / 'conda.sh').unlink()
        self.assert_success(self.dispatch_worker(run, 'single', SLURM_ARRAY_TASK_ID='0'))
        self.assertEqual((self.root / 'dispatch.txt').read_text().splitlines(), ['single:sub18:4'])
        calls = (self.root / 'python_calls.txt').read_text().splitlines()
        self.assertIn('decode_sub18_r1_to_s2_w1_dot_line_discrete.py', calls[-1].split('\t'))
        self.assertTrue((run / 'markers/single_0.done').is_file())

    def test_group_rejects_a_changed_cohort_before_running_the_group_decoder(self):
        self.assert_success(self.submit())
        run = self.run_dir()
        write_lf(run / 'bundle/subjects.json', '["sub999"]\n')
        result = self.dispatch_worker(run, 'group')
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((run / 'markers/group.failed').is_file())
        self.assertFalse((run / 'markers/group.done').exists())
        self.assertFalse((self.root / 'dispatch.txt').exists())

    def test_group_rejects_modified_frozen_runtime_before_running_the_group_decoder(self):
        self.assert_success(self.submit())
        run = self.run_dir()
        with (run / 'runtime' / CORE_NAME).open('a', encoding='utf-8', newline='\n') as stream:
            stream.write('# changed after submission\n')
        result = self.dispatch_worker(run, 'group')
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((run / 'markers/group.failed').is_file())
        self.assertFalse((run / 'markers/group.done').exists())
        self.assertFalse((self.root / 'dispatch.txt').exists())

    def test_group_uses_frozen_script_and_selected_cohort_after_sources_change(self):
        self.assert_success(self.submit('--subjects sub19'))
        run = self.run_dir()
        write_lf(self.code / GROUP_NAME, "raise SystemExit('canonical group was edited')\n")
        self.assert_success(self.dispatch_worker(run, 'group'))
        self.assertEqual((self.root / 'dispatch.txt').read_text().splitlines(), ['group:sub19'])
        self.assertTrue((run / 'markers/group.done').is_file())
        self.assertFalse((run / 'markers/group.failed').exists())

    def test_group_failure_returns_the_decoder_status_and_marks_failure(self):
        self.assert_success(self.submit())
        run = self.run_dir()
        result = self.dispatch_worker(run, 'group', MOCK_GROUP_EXIT='9')
        self.assertEqual(result.returncode, 9, result.stdout + result.stderr)
        self.assertTrue((run / 'markers/group.failed').is_file())
        self.assertFalse((run / 'markers/group.done').exists())

    def test_launcher_and_generated_workers_have_valid_bash_syntax(self):
        self.assert_success(self.submit())
        run = self.run_dir()
        for path in (ENTRY, run / 'run_single.sh', run / 'run_group.sh'):
            with self.subTest(path=path.name):
                syntax = subprocess.run([str(BASH), '-n', posix(path)], capture_output=True,
                                        text=True, encoding='utf-8', errors='replace')
                self.assertEqual(syntax.returncode, 0, syntax.stdout + syntax.stderr)
        for path in (run / 'run_single.sh', run / 'run_group.sh'):
            self.assertTrue(path.read_text().startswith('#!/bin/bash -l\n'))


if __name__ == '__main__':
    unittest.main()
