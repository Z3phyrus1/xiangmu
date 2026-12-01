"""Exercise real LOSO generators and scheduler dependency/marker wiring."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'scripts/py'
ENTRY = BASE / 'submit_dot_line_loso_slurm.sh'
BASH = Path('D:/Git/bin/bash.exe') if os.name == 'nt' else Path('/bin/bash')

def posix(path):
    value = Path(path).resolve().as_posix()
    return '/' + value[0].lower() + value[2:] if os.name == 'nt' else value

def native(value):
    return Path(value[1].upper() + ':' + value[2:]) if os.name == 'nt' and value.startswith('/') else Path(value)

@unittest.skipUnless(BASH.is_file(), 'Bash is required for scheduler mocks')
class LosoSubmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='loso-slurm-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = self.root / 'scripts/py'
        self.bin = self.root / 'mockbin'
        self.bin.mkdir(parents=True)
        for category in ('discrete',):
            folder = self.base / ('3.decoding_' + category)
            folder.mkdir(parents=True)
            for name in ('44.0.cross_subject_dot_line_loso.py', '44.1.generate_jobs_dot_line_loso.py',
                         '45.0.group_dot_line_loso.py', 'utils.py', 'common_settings.py', 'eeg_baseline.py'):
                shutil.copy2(BASE / folder.name / name, folder / name)
            for subject in ('sub1', 'sub2'):
                clean = self.root / 'data' / ('clean_' + category) / subject
                clean.mkdir(parents=True)
                (clean / ('clean_epochs_task1_ICA_' + subject + '_sess1-epo.fif')).touch()
        self.stub('squeue', '''#!/bin/bash
[[ "${MOCK_ACTIVE:-}" == '' ]] || printf '80|%s\\n' "$MOCK_ACTIVE"
exit 0
''')
        self.stub('sbatch', '''#!/bin/bash
printf '%s\\t' "$@" >> "$DOT_LINE_LOSO_ROOT/sbatch_calls.txt"
printf '\\n' >> "$DOT_LINE_LOSO_ROOT/sbatch_calls.txt"
COUNT=$(wc -l < "$DOT_LINE_LOSO_ROOT/sbatch_calls.txt")
[[ "${MOCK_FAIL_AT:-0}" != "$COUNT" ]] || exit 8
printf '%s;cluster\\n' "$((8000 + COUNT))"
''')
        self.python = self.stub('mock_python', '''#!/bin/bash
if [[ "${1:-}" == -c ]]; then
    printf 'Runtime dependency check mocked for scheduler-only tests\\n'
    exit 0
fi
if [[ "${MOCK_GROUP_EXIT:-}" != '' && "${1:-}" == -u ]]; then
    printf '%s\\n' "$@" > "$DOT_LINE_LOSO_ROOT/group_worker_args.txt"
    exit "$MOCK_GROUP_EXIT"
fi
exec "$MOCK_ACTUAL_PYTHON" "$@"
''')

    def stub(self, name, content):
        path = self.bin / name
        path.write_text(content, encoding='utf-8', newline='\n')
        path.chmod(0o755)
        return path

    def shell(self, command, **variables):
        values = dict(USER='fixture', DOT_LINE_LOSO_ROOT=posix(self.root),
            DOT_LINE_LOSO_PYTHON=posix(self.python), MOCK_ACTUAL_PYTHON=posix(sys.executable))
        values.update(variables)
        prefix = ' '.join('export ' + key + '=' + shlex.quote(str(value)) + ';' for key, value in values.items())
        prefix += ' export PATH=' + shlex.quote(posix(self.bin)) + ':$PATH; '
        return subprocess.run([str(BASH), '-c', prefix + command], capture_output=True,
            text=True, encoding='utf-8', errors='replace', timeout=60)

    def submit(self, args='', **variables):
        return self.shell('bash ' + shlex.quote(posix(ENTRY)) + ' ' + args, **variables)

    def run_dir(self):
        return native((self.base / 'latest_dot_line_loso_run.txt').read_text().strip())

    def test_preparation_fold_and_group_dependencies_and_resources(self):
        result = self.submit()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        work = self.run_dir()
        self.assertEqual(len((work / 'prepare_tasks.txt').read_text().splitlines()), 2)
        self.assertEqual(len((work / 'fold_tasks.txt').read_text().splitlines()), 8)
        self.assertEqual(len((work / 'group_tasks.txt').read_text().splitlines()), 1)
        self.assertNotIn('nondiscrete', (work / 'group_tasks.txt').read_text())
        calls = (self.root / 'sbatch_calls.txt').read_text().splitlines()
        self.assertEqual(len(calls), 3)
        for item in ('--array=0-1%4', '--cpus-per-task=1', '--mem=32G', '--account=ChenQi_13'):
            self.assertIn(item, calls[0])
        for item in ('--array=0-7%4', '--dependency=afterok:8001', '--cpus-per-task=4', '--mem=32G'):
            self.assertIn(item, calls[1])
        for item in ('--array=0-0', '--dependency=afterok:8002', '--cpus-per-task=1', '--mem=16G'):
            self.assertIn(item, calls[2])
        self.assertEqual((work / 'job_ids.txt').read_text().splitlines(), ['prepare=8001', 'fold=8002', 'group=8003'])
        for stage in ('prepare', 'fold', 'group'):
            check = subprocess.run([str(BASH), '-n', str(work / ('run_' + stage + '.sh'))], capture_output=True, text=True)
            self.assertEqual(check.returncode, 0, check.stderr)

    def test_reuse_keeps_cohort_and_rejects_mutated_dependency(self):
        self.assertEqual(self.submit().returncode, 0)
        self.assertEqual(self.submit('--reuse').returncode, 0)
        calls = self.root / 'sbatch_calls.txt'
        self.assertEqual(len(calls.read_text().splitlines()), 6)
        copied = self.base / 'bash_dot_line_loso_run1_discrete/utils.py'
        copied.write_bytes(copied.read_bytes() + b'\n# changed after generation\n')
        result = self.submit('--reuse')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('source/dependency changed', result.stderr)
        self.assertEqual(len(calls.read_text().splitlines()), 6)

    def test_active_standalone_or_array_task_blocks_submission(self):
        for job in ('dl-loso-sub1_s1_w1_dot_to_line_discrete', 'dl-loso-fold', 'dl-loso-prepare'):
            with self.subTest(job=job):
                result = self.submit(MOCK_ACTIVE=job)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('Finish active LOSO tasks', result.stderr)
                self.assertFalse((self.root / 'sbatch_calls.txt').exists())
        self.assertFalse((self.base / '.dot_line_loso_submit.lock').exists())

    def test_worker_group_success_and_failure_markers(self):
        self.assertEqual(self.submit().returncode, 0)
        work = self.run_dir()
        command = 'SLURM_ARRAY_TASK_ID=0 bash ' + shlex.quote(posix(work / 'run_group.sh'))
        passed = self.shell(command, MOCK_GROUP_EXIT='0')
        self.assertEqual(passed.returncode, 0, passed.stdout + passed.stderr)
        self.assertTrue((work / 'markers/group_0.done').is_file())
        args = (self.root / 'group_worker_args.txt').read_text()
        self.assertIn('--n-permutations\n5000', args)
        command = 'SLURM_ARRAY_TASK_ID=0 bash ' + shlex.quote(posix(work / 'run_group.sh'))
        failed = self.shell(command, MOCK_GROUP_EXIT='7')
        self.assertEqual(failed.returncode, 7, failed.stdout + failed.stderr)
        self.assertTrue((work / 'markers/group_0.failed').is_file())
        self.assertFalse((work / 'markers/group_0.done').exists())

    def test_partial_submission_retains_id_and_no_invalid_values_submit(self):
        result = self.submit(MOCK_FAIL_AT='2')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((self.run_dir() / 'job_ids.txt').read_text().strip(), 'prepare=8001')
        before = len((self.root / 'sbatch_calls.txt').read_text().splitlines())
        for kwargs in (dict(DOT_LINE_LOSO_PARALLEL='0'), dict(DOT_LINE_LOSO_PERMUTATIONS='-1')):
            result = self.submit('--reuse', **kwargs)
            self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len((self.root / 'sbatch_calls.txt').read_text().splitlines()), before)

if __name__ == '__main__':
    unittest.main(verbosity=2)
