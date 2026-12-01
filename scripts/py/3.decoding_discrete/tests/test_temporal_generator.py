"""Generated temporal tasks must be self-contained and usable without Slurm."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CATEGORY = ROOT.name.split("3.decoding_", 1)[1]
sys.path.insert(0, str(ROOT))


class TemporalGeneratorTests(unittest.TestCase):
    def setUp(self):
        path = ROOT / "5.1.generate_jobs_generalization_all.py"
        self.assertTrue(path.exists(), "The temporal-generalization task generator is missing")
        spec = importlib.util.spec_from_file_location("temporal_generator_test", path)
        self.generator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.generator)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_subject_discovery_is_numeric_and_rejects_missing_selection(self):
        eeg = self.root / "eeg"
        for subject in ("sub79", "sub2", "sub_backup"):
            (eeg / subject).mkdir(parents=True)
        self.assertEqual(self.generator.discover_subjects(eeg, "auto"), ["sub2", "sub79"])
        with self.assertRaises(FileNotFoundError):
            self.generator.discover_subjects(eeg, ["sub80"])

    def test_tasks_include_dependencies_and_run_the_generated_entry_point(self):
        output = self.generator.generate_subject_bundle(
            ["sub79"], self.root / "jobs"
        )
        self.assertEqual(len(list(output.glob("decode_*.py"))), 1)
        self.assertEqual(len(list(output.glob("proc_*.sh"))), 1)
        for dependency in self.generator.dependencies:
            self.assertEqual((output / dependency.name).read_bytes(), dependency.read_bytes())
        for generated in output.glob("decode_*.py"):
            compile(generated.read_text(encoding="utf-8"), str(generated), "exec")
            self.assertTrue(generated.stem.endswith("_" + CATEGORY))
        task = output / ("decode_sub79_standard_" + CATEGORY + ".py")
        result = subprocess.run(
            [sys.executable, "-X", "utf8", str(task), "--list-conditions"],
            cwd=output, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            encoding="utf-8", timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("s1_to_r1_acc2_all_all", result.stdout)
        self.assertNotIn("abs1_minus_w1", result.stdout)
        self.assertEqual(len(result.stdout.strip().splitlines()), 9)
        bash = Path("D:/Git/bin/bash.exe")
        if bash.exists():
            for shell in output.glob("*.sh"):
                check = subprocess.run([str(bash), "-n", str(shell)], capture_output=True, text=True)
                self.assertEqual(check.returncode, 0, check.stderr)
                self.assertNotIn("\r", shell.read_bytes().decode("utf-8"))
        self.assertNotIn("SLURM_SUBMIT_DIR", (output / "run_all_ssh.sh").read_text())

    def test_generation_rejects_bad_families_and_never_overwrites(self):
        target = self.root / "jobs"
        with self.assertRaises(ValueError):
            self.generator.generate_subject_bundle(["sub79"], target, family_selection=["typo"])
        self.assertFalse(target.exists())
        with self.assertRaises(ValueError):
            self.generator.generate_subject_bundle(["sub79"], target, family_selection=["sliding_all"])
        self.assertFalse(target.exists())
        self.generator.generate_subject_bundle(["sub79"], target, family_selection=["standard"])
        marker = target / "keep.txt"
        marker.write_text("existing output", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.generator.generate_subject_bundle(["sub79"], target, family_selection=["standard"])
        self.assertEqual(marker.read_text(encoding="utf-8"), "existing output")


if __name__ == "__main__":
    unittest.main()
