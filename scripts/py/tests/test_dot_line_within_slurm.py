"""Run the thin Slurm helper with local generators and scheduler stubs only."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
ENTRY = REPO / 'scripts/py/submit_dot_line_within_slurm.sh'
BASH = Path('D:/Git/bin/bash.exe') if os.name == 'nt' else Path('/bin/bash')


def posix(path):
    value = Path(path).resolve().as_posix()
    return '/' + value[0].lower() + value[2:] if os.name == 'nt' else value


def native(value):
    if os.name == 'nt' and value.startswith('/') and value[2:3] == '/':
        value = value[1].upper() + ':' + value[2:]
    return Path(value)


GENERATOR = '''import os
from pathlib import Path
CATEGORY = {category!r}
PROJECT_ROOT = Path(__file__).resolve().parents[3]
CLEAN_EEG_ROOT = PROJECT_ROOT / 'data' / ('clean_' + CATEGORY)
scripts_folder = PROJECT_ROOT / ('generated_' + CATEGORY)
subjects = 'auto'
load_data = ('s1', 's2')
decode_type = ('w1',)
domain = ('dot', 'line')
n_jobs = int(os.environ.get('MOCK_NONDISC_CPU', '4')) if CATEGORY == 'nondiscrete' else 4
mem = 5
wall_time = '100:00:00'
account = 'ChenQi_13'
node = ntasks_per_node = 1
def _validate_configuration():
    return load_data, decode_type, domain
def discover_subjects(root, selection):
    return ['sub18', 'sub19'] if CATEGORY == 'discrete' else ['sub28']
def generate_subject_bundle(names):
    scripts_folder.mkdir()
    for dependency in ('common_settings.py', 'utils.py', 'eeg_baseline.py'):
        (scripts_folder / dependency).write_text('# standalone dependency\\n')
    jobs = []
    for subject in names:
        for lock in load_data:
            for task_domain in domain:
                key = f'{{subject}}_{{lock}}_w1_{{task_domain}}_{{CATEGORY}}'
                name = f'proc_{{key}}.sh'
                header = ('#!/bin/bash -l\\n#SBATCH --cpus-per-task=' + str(n_jobs) +
                    '\\n#SBATCH --mem-per-cpu=5G\\n#SBATCH --time=100:00:00' +
                    '\\n#SBATCH --account=ChenQi_13\\n#SBATCH --nodes=1' +
                    '\\n#SBATCH --ntasks-per-node=1\\n')
                body = 'printf "single:%s\\\\n" "' + key + '" >> "$DOT_LINE_WITHIN_ROOT/dispatch.txt"\\nexit "${{MOCK_TASK_EXIT:-0}}"\\n'
                (scripts_folder / name).write_text(header + body)
                (scripts_folder / f'decode_{{key}}.py').write_text('# customized standalone source\\n')
                jobs.append(name)
    (scripts_folder / 'jobs.txt').write_text('\\n'.join(jobs) + '\\n')
    return scripts_folder
'''


@unittest.skipUnless(BASH.is_file(), 'Bash required for scheduler mocks')
class DotLineWithinSlurmTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='within slurm ', dir=REPO / 'tmp')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.base = self.root / 'scripts/py'
        self.base.mkdir(parents=True)
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        for category in ('discrete',):
            folder = self.base / ('3.decoding_' + category)
            folder.mkdir()
            (folder / '42.1.generate_jobs_dot_line_within_decoding.py').write_text(
                GENERATOR.format(category=category), encoding='utf-8')
            (folder / '43.0.group_dot_line_within_decoding_cluster.py').write_text(
                'import sys\nprint(sys.argv)\n', encoding='utf-8')
        (self.base / '3.decoding_discrete/43.1.group_dot_line_within_decoding_category_comparison.py').write_text(
            'import sys\nprint(sys.argv)\n', encoding='utf-8')
        self.write_stub('squeue', '''#!/bin/bash
count=0
[[ ! -f "$DOT_LINE_WITHIN_ROOT/queue_calls" ]] || count=$(cat "$DOT_LINE_WITHIN_ROOT/queue_calls")
count=$((count + 1)); printf '%s' "$count" > "$DOT_LINE_WITHIN_ROOT/queue_calls"
[[ "${MOCK_MODE:-}" != active ]] || printf '100|%s\\n' "${MOCK_ACTIVE_NAME:-conf-ge-single}"
if [[ "${MOCK_MODE:-}" == queue_failure && "$count" -ge 3 ]]; then exit 9; fi
''')
        self.write_stub('sbatch', '''#!/bin/bash
printf '%s\\t' "$@" >> "$DOT_LINE_WITHIN_ROOT/sbatch_calls.txt"
printf '\\n' >> "$DOT_LINE_WITHIN_ROOT/sbatch_calls.txt"
count=$(wc -l < "$DOT_LINE_WITHIN_ROOT/sbatch_calls.txt")
printf '%s;cluster\\n' "$((7000 + count))"
''')
        self.python = self.write_stub('mock_python', '''#!/bin/bash
printf '%s\\t' "$@" >> "$DOT_LINE_WITHIN_ROOT/python_calls.txt"
printf '\\n' >> "$DOT_LINE_WITHIN_ROOT/python_calls.txt"
exec "$MOCK_ACTUAL_PYTHON" "$@"
''')

    def write_stub(self, name, content):
        path = self.bin / name
        path.write_text(content, encoding='utf-8', newline='\n')
        path.chmod(0o755)
        return path

    def run_bash(self, command, **variables):
        values = dict(USER='fixture', DOT_LINE_WITHIN_ROOT=posix(self.root),
            DOT_LINE_WITHIN_PYTHON=posix(self.python), MOCK_ACTUAL_PYTHON=posix(sys.executable))
        values.update(variables)
        exports = ' '.join('export ' + key + '=' + shlex.quote(str(value)) + ';'
                           for key, value in values.items())
        prefix = exports + ' export PATH=' + shlex.quote(posix(self.bin)) + ':$PATH; '
        return subprocess.run([str(BASH), '-c', prefix + command], capture_output=True,
            text=True, encoding='utf-8', errors='replace', timeout=40)

    def submit(self, arguments='', **variables):
        return self.run_bash('bash ' + shlex.quote(posix(ENTRY)) + ' ' + arguments, **variables)

    def run_dir(self):
        return native((self.base / 'latest_dot_line_within_run.txt').read_text().strip())

    def test_four_jobs_per_subject_arrays_dependencies_and_resources(self):
        result = self.submit()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        run = self.run_dir()
        singles = (run / 'single_tasks.txt').read_text().splitlines()
        groups = (run / 'group_tasks.txt').read_text().splitlines()
        self.assertEqual(len(singles), 8)
        self.assertEqual(len(groups), 1)
        self.assertTrue(all('discrete' in path and 'nondiscrete' not in path for path in singles + groups))
        self.assertIn('43.0.', groups[0])
        calls = (self.root / 'sbatch_calls.txt').read_text().splitlines()
        self.assertEqual(len(calls), 2)
        for wanted in ('--array=0-7%4', '--cpus-per-task=4', '--mem-per-cpu=5G',
                       '--time=100:00:00', '--account=ChenQi_13'):
            self.assertIn(wanted, calls[0])
        for wanted in ('--array=0-0', '--dependency=afterok:7001', '--cpus-per-task=1', '--mem=16G'):
            self.assertIn(wanted, calls[1])
        self.assertIn('single=7001', (run / 'job_ids.txt').read_text())
        self.assertIn('group=7002', (run / 'job_ids.txt').read_text())
        for path in run.glob('run_*.sh'):
            self.assertTrue(path.read_text().startswith('#!/bin/bash -l\n'))
            syntax = subprocess.run([str(BASH), '-n', str(path)], capture_output=True, text=True)
            self.assertEqual(syntax.returncode, 0, syntax.stderr)

    def test_related_active_jobs_prevent_generation_or_submission(self):
        for name in ('conf-ge-single', 'group-replot-v3', 'sourcechecked-single',
                     'dl-within-single', 'dl-within-group'):
            result = self.submit(MOCK_MODE='active', MOCK_ACTIVE_NAME=name)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Wait for active', result.stderr)
            self.assertFalse((self.root / 'sbatch_calls.txt').exists())
            self.assertFalse((self.root / 'generated_discrete').exists())

    def test_retired_nondiscrete_resources_are_not_loaded(self):
        result = self.submit(MOCK_NONDISC_CPU='2')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((self.root / 'generated_nondiscrete').exists())

    def test_existing_bundles_require_explicit_reuse_and_keep_sources(self):
        result = self.submit()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        source = next((self.root / 'generated_discrete').glob('decode_*.py'))
        source.write_text('# original customized source; preserve\n')
        result = self.submit()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len((self.root / 'sbatch_calls.txt').read_text().splitlines()), 2)
        result = self.submit('--reuse', DOT_LINE_WITHIN_PARALLEL='2')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(source.read_text(), '# original customized source; preserve\n')
        self.assertIn('--array=0-7%2', (self.root / 'sbatch_calls.txt').read_text())

    def test_reuse_rejects_missing_proc_or_custom_python(self):
        result = self.submit()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        folder = self.root / 'generated_discrete'
        for pattern in ('proc_*.sh', 'decode_*.py'):
            path = next(folder.glob(pattern))
            before = path.read_bytes()
            path.unlink()
            result = self.submit('--reuse')
            self.assertNotEqual(result.returncode, 0)
            path.write_bytes(before)
        self.assertEqual(len((self.root / 'sbatch_calls.txt').read_text().splitlines()), 2)

    def test_local_dispatch_runs_proc_and_only_selected_group_with_markers(self):
        result = self.submit()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        run = self.run_dir()
        for stage, index in (('single', '0'), ('group', '0')):
            result = self.run_bash('bash ' + shlex.quote(posix(run / f'run_{stage}.sh')),
                                   SLURM_ARRAY_TASK_ID=index, SLURM_JOB_ID='7000')
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue((run / 'markers' / f'{stage}_{index}.done').is_file())
        self.assertEqual(len((self.root / 'dispatch.txt').read_text().splitlines()), 1)
        calls = (self.root / 'python_calls.txt').read_text().splitlines()
        self.assertIn('43.0.group_dot_line_within_decoding_cluster.py', calls[-1])
        self.assertIn('--load-data\ts1\ts2\t--decode-type\tw1\t--domain\tdot\tline', calls[-1])

    def test_failed_task_returns_failure_and_never_gets_success_marker(self):
        result = self.submit()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        run = self.run_dir()
        result = self.run_bash('bash ' + shlex.quote(posix(run / 'run_single.sh')),
            SLURM_ARRAY_TASK_ID='0', SLURM_JOB_ID='7000', MOCK_TASK_EXIT='7')
        self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
        self.assertFalse((run / 'markers/single_0.done').exists())
        self.assertTrue((run / 'markers/single_0.failed').is_file())
        self.assertEqual((run / 'markers/single_0.exitcode').read_text().strip(), '7')

    def test_instant_completion_or_final_queue_error_keeps_submission_success(self):
        result = self.submit(MOCK_MODE='queue_failure')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        run = self.run_dir()
        self.assertIn('single=7001', (run / 'job_ids.txt').read_text())
        self.assertIn('group=7002', (run / 'job_ids.txt').read_text())
        self.assertFalse((self.root / 'results').exists())
        self.assertFalse((self.root / 'figures').exists())


if __name__ == '__main__':
    unittest.main()
