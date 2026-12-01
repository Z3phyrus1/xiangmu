"""Execute the recovery CLI, guarding help and invalid options before fitting."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ENTRY = Path(__file__).resolve().parents[1] / '0.0.refit_ica_and_verify.py'


class RefitCliTests(unittest.TestCase):
    def test_help_runs_without_reading_or_fitting_user_data(self):
        result = subprocess.run([sys.executable, str(ENTRY), '--help'],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--check-inputs', result.stdout)
        self.assertIn('--settings-path', result.stdout)

    def test_invalid_cpu_count_stops_before_creating_output(self):
        with tempfile.TemporaryDirectory() as name:
            output = Path(name) / 'models'
            result = subprocess.run([sys.executable, str(ENTRY), '--n-jobs', '0',
                                      '--output-root', str(output)],
                                     capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn('--n-jobs', result.stderr)
            self.assertFalse(output.exists())

    def test_real_preflight_cli_checks_fixture_without_creating_models(self):
        from test_ica_refit import make_refit_recording
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            make_refit_recording(root)
            output = root / 'unused_recovery_output'
            result = subprocess.run([sys.executable, str(ENTRY), '--subject', 'sub1',
                                      '--project-root', str(root), '--check-inputs',
                                      '--output-root', str(output)],
                                     capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report['status'], 'checked')
            self.assertEqual(report['subject'], 'sub1')
            self.assertEqual(len(report['records']), 1)
            self.assertFalse(output.exists())
            self.assertFalse((root / 'results/tfr_ica_refit_verified').exists())

    def test_real_fitting_cli_publishes_verified_models_at_explicit_output_root(self):
        from test_ica_refit import make_refit_recording
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            recording = make_refit_recording(root)
            references = root / 'data/clean_discrete/sub1'
            before = {p: p.read_bytes() for p in references.glob('*.fif')}
            output = root / 'results' / 'ICA output with spaces'
            result = subprocess.run([sys.executable, str(ENTRY), '--subject', 'sub1',
                                      '--project-root', str(root), '--output-root', str(output)],
                                     capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stderr)
            status = json.loads((output / 'sub1/status.json').read_text())
            self.assertEqual(status['status'], 'verified')
            self.assertEqual(status['subject'], 'sub1')
            model = output / 'sub1' / recording / (recording + '-ica.fif')
            self.assertTrue(model.is_file())
            for path, content in before.items():
                self.assertEqual(path.read_bytes(), content)


if __name__ == '__main__':
    unittest.main()
