"""The SSH runner must dispatch only the requested independent workflows."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CATEGORY = ROOT.name.split('3.decoding_', 1)[1]
WORKFLOWS = (
    ('standard', '5.0.single_subject_generalization_all.py', '6.0.group_generalization_all_cluster.py'),
    ('session_compare', '9.0.single_subject_generalization_session_compare.py', '10.0.group_generalization_session_compare_cluster.py'),
    ('confidence_conditioned', '13.0.single_subject_generalization_confidence_conditioned.py', '14.0.group_generalization_confidence_conditioned_cluster.py'),
    ('confidence_distance', '17.0.single_subject_generalization_confidence_distance.py', '18.0.group_generalization_confidence_distance_cluster.py'),
    ('gateabs2', '21.0.single_subject_generalization_gateabs2.py', '22.0.group_generalization_gateabs2_cluster.py'),
    ('confidence_by_difficulty', '25.0.single_subject_generalization_confidence_by_difficulty.py', '26.0.group_generalization_confidence_by_difficulty_cluster.py'),
)


class GeneralizationSSHTests(unittest.TestCase):
    def setUp(self):
        self.bash = Path('D:/Git/bin/bash.exe') if os.name == 'nt' else shutil.which('bash')
        if not self.bash or not Path(self.bash).is_file():
            self.skipTest('Bash is unavailable')
        source = ROOT / 'run_generalization_ssh.sh'
        self.assertTrue(source.is_file(), 'The complete independent SSH workflow runner is missing')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        project = Path(self.temp.name)
        self.folder = project / 'scripts' / 'py' / ('3.decoding_' + CATEGORY)
        self.folder.mkdir(parents=True)
        shutil.copy2(source, self.folder / source.name)
        for family, single, group in WORKFLOWS:
            for name in (single, group):
                (self.folder / name).write_text('# Stub entry; dispatched to test interpreter only.\n')
        for subject in ('sub18', 'sub20', 'sub_backup'):
            (project / 'data' / ('clean_' + CATEGORY) / subject).mkdir(parents=True)
        self.trace = project / 'trace.txt'
        fake = project / 'test_python.sh'
        with fake.open('w', encoding='utf-8', newline='\n') as handle:
            handle.write('''#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$DECODE_TEST_TRACE"
if [[ "${DECODE_TEST_FAIL:-}" == "subject" && "$*" == *"5.0.single_subject_generalization_all.py"* && "$*" == *"--subject sub18"* ]]; then exit 7; fi
if [[ "${DECODE_TEST_FAIL:-}" == "group" && "$*" == *"6.0.group_generalization_all_cluster.py"* ]]; then exit 8; fi
exit 0
''')
        fake.chmod(0o755)
        self.environment = dict(os.environ, DECODING_PYTHON=str(fake).replace('\\', '/'),
                                DECODE_TEST_TRACE=str(self.trace).replace('\\', '/'))

    def run_runner(self, arguments=(), failure=''):
        env = dict(self.environment, DECODE_TEST_FAIL=failure)
        return subprocess.run([str(self.bash), str(self.folder / 'run_generalization_ssh.sh'), *arguments],
                              cwd=self.folder, env=env, capture_output=True, text=True, encoding='utf-8', timeout=30)

    def trace_lines(self):
        return self.trace.read_text(encoding='utf-8').splitlines() if self.trace.exists() else []

    def test_default_dispatches_two_subjects_then_group_for_each_current_family(self):
        result = self.run_runner()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        expected = []
        for family, single, group in WORKFLOWS:
            expected.extend('-u %s --subject %s --families %s --n-jobs 1' % (single, subject, family)
                            for subject in ('sub18', 'sub20'))
            expected.append('-u %s --families %s --n-jobs 1' % (group, family))
        self.assertEqual(self.trace_lines(), expected)
        self.assertNotIn('sliding_all', '\n'.join(self.trace_lines()))
        self.assertNotIn('session_legacy', '\n'.join(self.trace_lines()))

    def test_failure_skips_only_affected_group_and_continues_later_workflows(self):
        result = self.run_runner(['standard', 'confidence_distance'], failure='subject')
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        lines = self.trace_lines()
        self.assertEqual(len(lines), 5)
        self.assertFalse(any('6.0.group_' in line for line in lines))
        self.assertIn('18.0.group_generalization_confidence_distance_cluster.py', lines[-1])
        self.assertIn('GROUP_SKIPPED standard', result.stdout)

    def test_group_failure_is_reported_and_later_workflows_continue(self):
        result = self.run_runner(['standard', 'confidence_distance'], failure='group')
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(len(self.trace_lines()), 6)
        self.assertIn('GROUP_FAILED standard', result.stdout)
        self.assertIn('18.0.group_generalization_confidence_distance_cluster.py', self.trace_lines()[-1])

    def test_preflight_checks_all_requested_entries_before_starting_any_subject(self):
        (self.folder / WORKFLOWS[-1][2]).unlink()
        result = self.run_runner()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.trace_lines(), [])

    def test_list_and_unknown_family_never_start_models(self):
        result = self.run_runner(['--list'])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('standard: 5.0 -> 6.0; conditions=9', result.stdout)
        self.assertIn('session_compare: 9.0 -> 10.0; conditions=18', result.stdout)
        self.assertIn('confidence_distance: 17.0 -> 18.0; conditions=12', result.stdout)
        self.assertIn('confidence_by_difficulty: 25.0 -> 26.0; conditions=27', result.stdout)
        self.assertEqual(self.trace_lines(), [])
        for family in ('sliding_all', 'session_legacy', 'typo'):
            result = self.run_runner([family])
            self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.trace_lines(), [])


if __name__ == '__main__':
    unittest.main()
