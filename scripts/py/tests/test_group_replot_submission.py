"""Compatibility launchers select the current discrete scheduler."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
BASH = Path("D:/Git/bin/bash.exe") if os.name == "nt" else Path("/bin/bash")


def posix(path):
    value = Path(path).resolve().as_posix()
    return "/" + value[0].lower() + value[2:] if os.name == "nt" else value


@unittest.skipUnless(BASH.is_file(), "Bash is needed")
class DiscreteGroupCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="discrete group wrappers ", dir=ROOT / "tmp")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = self.root / "scripts/py"
        self.base.mkdir(parents=True)
        for name in ("submit_sliding_group_replots_v2.sh", "submit_sliding_group_replots_v3.sh",
                     "run_group_style_v3.sh", "check_group_style_v3.sh"):
            (self.base / name).write_bytes((ROOT / "scripts/py" / name).read_bytes())
        self.write("submit_all_sliding_group_replots.sh", """#!/bin/bash
printf '%s\\n' "$@" > "$GROUP_REPLOT_ROOT/sliding_args.txt"
for option in "$@"; do [[ "$option" != --dry-run ]] || exit 0; done
run="$GROUP_REPLOT_ROOT/scripts/py/mock_sliding"
mkdir -p "$run/logs"
printf 'task\\n%.0s' {1..10} > "$run/tasks.tsv"
printf '12345\\n' > "$run/job_id.txt"
printf 'DONE task\\n' > "$run/logs/out_12345_0.log"
printf '%s\\n' "$run" > "$GROUP_REPLOT_ROOT/scripts/py/latest_all_sliding_group_replot_run.txt"
printf 'Run directory: %s\\nSubmitted 10 tasks. Job ID: 12345\\n' "$run"
""")
        self.write("run_pfi41_within_cluster.sh", """#!/bin/bash
[[ "${MOCK_PFI_FAIL:-}" != 1 ]] || exit 9
run="$PFI41_ROOT/scripts/py/mock_pfi"
mkdir -p "$run/logs"
printf '12346\\n' > "$run/job_id.txt"
printf 'DONE confidence_pfi_stage_discrete\\n' > "$run/logs/out_12346.log"
printf '%s\\n' "$run" > "$PFI41_ROOT/scripts/py/latest_pfi41_replot_run.txt"
""")
        self.bin = self.root / "bin"
        self.bin.mkdir()
        (self.bin / "squeue").write_bytes(b"#!/bin/bash\nexit 0\n")

    def write(self, name, text):
        (self.base / name).write_bytes(text.encode("utf-8"))

    def run_script(self, name, args="", **variables):
        env = dict(GROUP_REPLOT_ROOT=posix(self.root), GROUP_REPLOT_PYTHON="/fixture/python")
        env.update(variables)
        prefix = "".join("export " + key + "=" + shlex.quote(value) + "; " for key, value in env.items())
        prefix += "export PATH=" + shlex.quote(posix(self.bin)) + ":$PATH; "
        return subprocess.run([str(BASH), "-c", prefix + "bash " + shlex.quote(posix(self.base / name)) + " " + args],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)

    def test_v2_uses_current_scheduler_and_accepts_retired_include_legacy_flag(self):
        result = self.run_script("submit_sliding_group_replots_v2.sh", "--include-legacy --dry-run")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual((self.root / "sliding_args.txt").read_text().splitlines(), ["--dry-run"])

    def test_v3_dry_run_does_not_submit_pfi(self):
        result = self.run_script("submit_sliding_group_replots_v3.sh", "--max-concurrent 2 --dry-run")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((self.base / "latest_pfi41_replot_run.txt").exists())

    def test_v3_submits_updated_sources_without_any_deployment_zip(self):
        result = self.run_script("run_group_style_v3.sh")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Starting discrete group replots", result.stdout)
        self.assertFalse(list(self.base.glob("*.zip")))
        check = self.run_script("check_group_style_v3.sh")
        self.assertEqual(check.returncode, 0, check.stdout + check.stderr)
        self.assertIn("Sliding: 1 / 10", check.stdout)
        self.assertIn("PFI: 1 / 1", check.stdout)
        self.assertIn("Total: 2 / 11", check.stdout)

    def test_partial_submission_keeps_the_new_sliding_run_visible(self):
        result = self.run_script("submit_sliding_group_replots_v3.sh", MOCK_PFI_FAIL="1")
        self.assertNotEqual(result.returncode, 0)
        pointer = (self.base / "latest_group_style_v3_run.txt").read_text().strip()
        self.assertTrue(Path(pointer.replace("/d/", "D:/", 1)).is_dir() if os.name == "nt" else Path(pointer).is_dir())
        check = self.run_script("check_group_style_v3.sh")
        self.assertIn("Sliding Job ID: 12345", check.stdout)
        self.assertIn("Submission is incomplete", check.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
