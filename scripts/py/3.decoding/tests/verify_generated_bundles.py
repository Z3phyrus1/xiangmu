"""Explicit lightweight verification; no EEG decoding or Slurm submission."""
import ast
import importlib.util
import json
import subprocess
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [
    ("1.2.generate_jobs_decoding.py", 180),
    ("3.1.generate_jobs_decoding_all.py", 180),
    ("6.1.generate_jobs_generalization_session_compare.py", 40),
    ("8.1.generate_jobs_decoding_session_compare.py", 360),
    ("10.1.generate_confidence_conditioned_auc.py", 20),
    ("17.1.generate_sliding_confidence_distance.py", 20),
]


def main():
    total = 0
    bash = shutil.which("bash") or ("D:/Git/bin/bash.exe" if Path("D:/Git/bin/bash.exe").is_file() else None)
    for filename, expected in CONFIGS:
        spec = importlib.util.spec_from_file_location("generator", ROOT / filename)
        generator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(generator)
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "bundle"
            generator.generate_subject_bundle(
                [f"sub{number}" for number in range(18, 38)], target_dir=target)
            python_files = sorted(target.glob("decode_*.py"))
            shells = sorted(target.glob("proc_*.sh"))
            assert len(python_files) == len(shells) == expected
            for path in target.glob("*.py"):
                compile(path.read_text(encoding="utf-8-sig"), str(path), "exec")
            shell = shells[0].read_text(encoding="utf-8")
            assert shell.startswith("#!/bin/bash -l\n")
            assert shell.endswith(f"python3 {python_files[0].name}\n")
            if bash:
                checked = subprocess.run([bash, "-n"], input="\n".join(
                    path.read_text(encoding="utf-8") for path in shells),
                    text=True, capture_output=True, timeout=60)
                if checked.returncode:
                    raise RuntimeError(checked.stderr)
            # Import/start the actual generated copy, with only bundled dependencies.
            completed = subprocess.run(
                [sys.executable, str(python_files[0]), "--help"],
                cwd=target, text=True, capture_output=True, timeout=90,
            )
            if completed.returncode:
                raise RuntimeError(f"{filename}: {completed.stderr}")
            assert "--subject" in completed.stdout
            # --help alone never reaches utils.load_selected_subject. Verify the
            # actual bundled module supplies every utils function called by the copy.
            tree = ast.parse(python_files[0].read_text(encoding="utf-8-sig"))
            required = sorted({node.func.attr for node in ast.walk(tree)
                               if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                               and isinstance(node.func.value, ast.Name) and node.func.value.id == "utils"})
            probe = (
                "import json,sys,utils; from pathlib import Path; "
                "assert Path(utils.__file__).resolve().parent == Path.cwd().resolve(); "
                "missing=[name for name in json.loads(sys.argv[1]) "
                "if not callable(getattr(utils,name,None))]; "
                "assert not missing, 'Bundled utils missing: '+repr(missing)"
            )
            checked = subprocess.run([sys.executable, "-c", probe, json.dumps(required)],
                                     cwd=target, text=True, capture_output=True, timeout=60)
            if checked.returncode:
                raise RuntimeError(f"{filename}: {checked.stderr}")
            print(f"{filename}: {expected} pairs, Python compile + generated --help + bundled utils API OK; bash -n={'OK' if bash else 'unavailable'}", flush=True)
            total += expected
    print(f"TOTAL: {total} Python/shell pairs verified; temporary bundles removed.")


if __name__ == "__main__":
    main()
