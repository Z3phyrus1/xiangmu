# -*- coding: utf-8 -*-
"""
Generate SLURM jobs for all single-subject decoding analyses.

This generator automatically discovers subjects from:

    ../../../data/clean_EEG/sub*

It does NOT use a hard-coded subject list.

It creates one SLURM job per subject.

Each job runs:

    python3 server_single_subject_decoding_all.py --subject subXX --analysis all

Usage:
    python batch_generator_decoding_all_subjects.py

Then on server:
    cd ../bash_decoding_jobs_all
    sh submit_all_jobs.sh
"""

import os
import re
from glob import glob
from shutil import copyfile


# ============================================================
# Server / SLURM settings
# ============================================================

CONDA_ENV_NAME = "neuro_decoding"

SOURCE_SCRIPT = "server_single_subject_decoding_all.py"

DEPENDENCIES = [
    "utils.py",
    "common_settings.py",
]

SCRIPTS_OUTPUT_DIR = "../bash_decoding_jobs_all"

CLEAN_EEG_ROOT = os.path.join(
    "..",
    "..",
    "..",
    "data",
    "clean_EEG",
)

# Which analysis to run:
#   all
#   confidence_by_difficulty
#   sliding_all
#   generalization
ANALYSIS = "all"


SLURM = {
    "job_prefix": "DecodeAll",
    "time": "24:00:00",
    "nodes": 1,
    "ntasks": 1,
    "cpus_per_task": 4,
    "mem": "24G",
    "account": "ChenQi_13",
}


# ============================================================
# Helpers
# ============================================================

def subject_number(subject):
    m = re.search(r'\d+', subject)
    return int(m.group()) if m else 999999


def discover_subjects(clean_eeg_root):
    pattern = os.path.join(clean_eeg_root, "sub*")
    dirs = sorted(glob(pattern))

    subjects = []

    for d in dirs:
        if not os.path.isdir(d):
            continue

        subject = os.path.basename(d)

        # basic validation
        if re.match(r'^sub\d+', subject):
            subjects.append(subject)

    subjects = sorted(subjects, key=subject_number)

    return subjects


def check_required_files():
    if not os.path.exists(SOURCE_SCRIPT):
        raise FileNotFoundError(
            f"Missing source script in current folder: {SOURCE_SCRIPT}"
        )

    for dep in DEPENDENCIES:
        if not os.path.exists(dep):
            raise FileNotFoundError(
                f"Missing dependency in current folder: {dep}"
            )


def write_job_script(subject, scripts_output_dir):
    job_name = f"{SLURM['job_prefix']}_{subject}"
    sh_name = f"run_{subject}.sh"
    sh_path = os.path.join(scripts_output_dir, sh_name)

    content = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --output=logs/{job_name}.out
#SBATCH --error=logs/{job_name}.err
#SBATCH --time={SLURM['time']}
#SBATCH --nodes={SLURM['nodes']}
#SBATCH --ntasks={SLURM['ntasks']}
#SBATCH --cpus-per-task={SLURM['cpus_per_task']}
#SBATCH --mem={SLURM['mem']}
#SBATCH --account={SLURM['account']}

source ~/.bashrc
conda activate {CONDA_ENV_NAME}

cd $SLURM_SUBMIT_DIR

python3 {SOURCE_SCRIPT} --subject {subject} --analysis {ANALYSIS}
"""

    with open(sh_path, "w", encoding="utf-8") as f:
        f.write(content)

    return sh_name


# ============================================================
# Main
# ============================================================

def main():
    print("===== BATCH GENERATOR: ALL SUBJECT DECODING =====")
    print(f"CLEAN_EEG_ROOT: {os.path.abspath(CLEAN_EEG_ROOT)}")
    print(f"SOURCE_SCRIPT: {SOURCE_SCRIPT}")
    print(f"ANALYSIS: {ANALYSIS}")
    print(f"OUTPUT DIR: {os.path.abspath(SCRIPTS_OUTPUT_DIR)}")

    check_required_files()

    subjects = discover_subjects(CLEAN_EEG_ROOT)

    if len(subjects) == 0:
        raise RuntimeError(
            f"No subject folders found in: {os.path.abspath(CLEAN_EEG_ROOT)}"
        )

    print(f"\nFound {len(subjects)} subjects:")
    for sub in subjects:
        print(f"  {sub}")

    os.makedirs(SCRIPTS_OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(SCRIPTS_OUTPUT_DIR, "logs"), exist_ok=True)

    # copy source script and dependencies
    copyfile(
        SOURCE_SCRIPT,
        os.path.join(SCRIPTS_OUTPUT_DIR, SOURCE_SCRIPT),
    )

    for dep in DEPENDENCIES:
        copyfile(
            dep,
            os.path.join(SCRIPTS_OUTPUT_DIR, dep),
        )

    submit_cmds = []

    for subject in subjects:
        sh_name = write_job_script(
            subject=subject,
            scripts_output_dir=SCRIPTS_OUTPUT_DIR,
        )
        submit_cmds.append(f"sbatch {sh_name}")

    submit_all_path = os.path.join(
        SCRIPTS_OUTPUT_DIR,
        "submit_all_jobs.sh",
    )

    with open(submit_all_path, "w", encoding="utf-8") as f:
        f.write("#!/bin/bash\n")
        f.write("\n".join(submit_cmds))
        f.write("\n")

    print("\nGenerated successfully.")
    print(f"Job scripts dir:\n  {os.path.abspath(SCRIPTS_OUTPUT_DIR)}")
    print("\nNext:")
    print(f"  cd {SCRIPTS_OUTPUT_DIR}")
    print("  sh submit_all_jobs.sh")


if __name__ == "__main__":
    main()