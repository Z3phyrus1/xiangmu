"""Generate behavioral LOSO jobs without submitting or fitting any model.

Edit the configuration below or override it through command line arguments.
Run this script on the server after placing the project and its data there:
generated files deliberately use the absolute paths of that machine.
"""

import argparse
import json
from pathlib import Path
import re
import shlex
import sys


# -------------------------- editable configuration --------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT.parent / "data/behavior_for_behavior/data_nu.txt.xlsx"
OUTPUT_ROOT = PROJECT_ROOT / "results/behavior_loso_rnn/run1"
JOB_DIR = PROJECT_ROOT / "bash_behavior_loso_rnn_run1"
HIDDEN_SIZES = [1, 2, 4, 8]
SEEDS = [1]
SUBJECTS = None  # Optional smoke/test subset; run.json still expects the cohort.
EPOCHS = 200
BATCH_SIZE = 512
LEARNING_RATE = 0.001
THREADS = 2
CONDA_SH = "/home/ChenQi_13/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV = "/home/ChenQi_13/miniconda3/envs/decoding_env"
MAX_CONCURRENT = 10
OVERWRITE = False
SLURM_ACCOUNT = "ChenQi_13"
SLURM_MEMORY = "8G"
SLURM_TIME = "24:00:00"
# ---------------------------------------------------------------------------


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DATA_PATH)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--job-dir", type=Path, default=JOB_DIR)
    parser.add_argument("--hidden-sizes", nargs="+", type=int, default=HIDDEN_SIZES)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--subjects", nargs="+", default=SUBJECTS,
                        help="Generate only these subjects for a smoke test; "
                             "the scientific run still expects the full cohort.")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument("--conda-env", default=CONDA_ENV)
    parser.add_argument("--conda-sh", default=CONDA_SH)
    parser.add_argument("--max-concurrent", type=int, default=MAX_CONCURRENT)
    parser.add_argument("--overwrite", action="store_true", default=OVERWRITE,
                        help="Replace generated files and permit fold reruns.")
    return parser


def _write(path, text):
    path.write_text(text, encoding="utf-8", newline="\n")
    if path.suffix == ".sh":
        path.chmod(path.stat().st_mode | 0o111)


def _slurm_header(name, log_path, threads, array=None):
    lines = ["#!/bin/bash -l", f"#SBATCH --job-name={name}",
             f"#SBATCH --account={SLURM_ACCOUNT}", "#SBATCH --nodes=1",
             "#SBATCH --ntasks=1", f"#SBATCH --cpus-per-task={threads}",
             f"#SBATCH --mem={SLURM_MEMORY}", f"#SBATCH --time={SLURM_TIME}",
             f"#SBATCH --output={shlex.quote(str(log_path))}"]
    if array:
        lines.append(f"#SBATCH --array={array}")
    return "\n".join(lines) + "\n\n"


def _shell_setup(args):
    return ("set -euo pipefail\n"
            f"source {shlex.quote(args.conda_sh)}\n"
            f"conda activate {shlex.quote(args.conda_env)}\n"
            "export PYTHONUNBUFFERED=1\n"
            f"export OMP_NUM_THREADS={args.threads}\n"
            f"export MKL_NUM_THREADS={args.threads}\n"
            f"cd {shlex.quote(str(PROJECT_ROOT))}\n\n")


def generate_jobs(args):
    """Validate the full cohort/configuration, then materialize local jobs."""
    import math

    for name in ["epochs", "batch_size", "threads", "max_concurrent"]:
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not args.hidden_sizes or any(value < 1 for value in args.hidden_sizes):
        raise ValueError("hidden_sizes must contain positive integers")
    if len(set(args.hidden_sizes)) != len(args.hidden_sizes):
        raise ValueError("hidden_sizes must be unique")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("seeds must be nonempty and unique")
    if any(seed < 0 for seed in args.seeds):
        raise ValueError("seeds must be nonnegative")
    for name in ["conda_sh", "conda_env"]:
        # These are server paths, which may intentionally be absent locally.
        if not getattr(args, name).startswith("/"):
            raise ValueError(f"{name} must be an absolute POSIX server path")

    args.data_path = args.data_path.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    args.job_dir = args.job_dir.expanduser().resolve()
    if args.job_dir.exists() and not args.job_dir.is_dir():
        raise ValueError(f"job_dir is not a directory: {args.job_dir}")
    if (args.job_dir.exists() and any(args.job_dir.iterdir())
            and not args.overwrite):
        raise FileExistsError(f"Job directory is nonempty: {args.job_dir}; "
                              "choose another path or use --overwrite")

    from behavior_loso_data import load_behavior_trials
    from behavior_loso import initialize_run

    trials = load_behavior_trials(args.data_path)
    subjects = sorted({str(subject) for subject in trials["subject"]})
    selected = subjects if args.subjects is None else [str(x) for x in args.subjects]
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("subjects must be nonempty and unique")
    unknown = set(selected) - set(subjects)
    if unknown:
        raise ValueError(f"Unknown subject(s): {sorted(unknown)}; cohort={subjects}")
    initialize_run(
        trials, args.output_root, data_path=args.data_path,
        hidden_sizes=args.hidden_sizes, seeds=args.seeds, epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.learning_rate,
    )
    args.job_dir.mkdir(parents=True, exist_ok=True)
    logs = args.job_dir / "logs"
    logs.mkdir(exist_ok=True)

    jobs = []
    training_entry = PROJECT_ROOT / "scripts/2.0.behavior_loso_rnn.py"
    for hidden_size in args.hidden_sizes:
        for seed in args.seeds:
            for subject in selected:
                # Include a sequence number so distinct ids cannot collide after
                # filename sanitizing (e.g. "A/B" and "A B").
                index = len(jobs)
                safe_subject = re.sub(r"[^A-Za-z0-9_.-]+", "_", subject)[:50]
                stem = f"job_{index:04d}_subject_{safe_subject}_h{hidden_size}_seed{seed}"
                python_path = args.job_dir / f"{stem}.py"
                shell_path = args.job_dir / f"{stem}.sh"
                argv = [str(training_entry), "--data-path", str(args.data_path),
                        "--output-root", str(args.output_root), "--subject", subject,
                        "--hidden-size", str(hidden_size), "--seed", str(seed),
                        "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
                        "--learning-rate", str(args.learning_rate), "--device", "cpu",
                        "--threads", str(args.threads)]
                if args.overwrite:
                    argv.append("--overwrite")
                _write(python_path,
                       '"""Generated behavioral LOSO fold; run with Python."""\n'
                       "import runpy\nimport sys\n\n"
                       f"sys.path.insert(0, {str(PROJECT_ROOT / 'scripts')!r})\n"
                       f"sys.argv = {argv!r}\n"
                       f"runpy.run_path({str(training_entry)!r}, run_name='__main__')\n")
                _write(shell_path,
                       _slurm_header(f"behavior_h{hidden_size}_s{seed}_{index}",
                                     logs / f"{stem}_%j.out", args.threads)
                       + _shell_setup(args)
                       + f"python -u {shlex.quote(str(python_path))}\n")
                jobs.append(dict(index=index, subject=subject, hidden_size=hidden_size,
                                 seed=seed, python_path=str(python_path),
                                 shell_path=str(shell_path)))

    array_path = args.job_dir / "submit_array.sh"
    array_body = (
        _slurm_header("behavior_loso", logs / "array_%A_%a.out", args.threads,
                      array=f"0-{len(jobs) - 1}%{args.max_concurrent}")
        + _shell_setup(args)
        + 'case "${SLURM_ARRAY_TASK_ID:?Run with sbatch --array or set this index}" in\n'
    )
    for job in jobs:
        array_body += (f"  {job['index']}) python -u "
                       f"{shlex.quote(job['python_path'])} ;;\n")
    array_body += '  *) echo "Invalid SLURM_ARRAY_TASK_ID" >&2; exit 2 ;;\nesac\n'
    _write(array_path, array_body)
    group_path = args.job_dir / "group_summary.sh"
    group_entry = PROJECT_ROOT / "scripts/2.2.group_behavior_loso_rnn.py"
    _write(group_path,
           _slurm_header("behavior_group", logs / "group_%j.out", args.threads)
           + _shell_setup(args)
           + f"python -u {shlex.quote(str(group_entry))} --output-root "
           + f"{shlex.quote(str(args.output_root))}\n")
    manifest = dict(
        schema_version=1, data_path=str(args.data_path), output_root=str(args.output_root),
        run_manifest=str(args.output_root / "run.json"), cohort_subjects=subjects,
        selected_subjects=selected, hidden_sizes=args.hidden_sizes, seeds=args.seeds,
        epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
        device="cpu", threads=args.threads, conda_sh=args.conda_sh,
        conda_env=args.conda_env, max_concurrent=args.max_concurrent,
        job_count=len(jobs), jobs=jobs, array_script=str(array_path),
        group_script=str(group_path), overwrite=args.overwrite,
        partial_selection=set(selected) != set(subjects),
    )
    _write(args.job_dir / "manifest.json",
           json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Generated {len(jobs)} jobs in {args.job_dir}. No jobs were submitted.")
    if manifest["partial_selection"]:
        print("Subject subset: run.json still expects all subjects; group summary "
              "will require the remaining folds or an explicit --allow-partial.")
    print("Submit on the server:")
    print(f"jid=$(sbatch --parsable {shlex.quote(str(array_path))})")
    print(f'sbatch --dependency="afterok:${{jid%%;*}}" '
          f"{shlex.quote(str(group_path))}")
    return manifest


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        generate_jobs(args)
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
