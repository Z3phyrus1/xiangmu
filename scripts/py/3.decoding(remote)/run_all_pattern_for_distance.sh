#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Submit 17.0 sliding confidence-distance regression
# for every subject under data/clean_EEG/sub*.
#
# Usage:
#   conda activate <your-current-env>
#   bash run_all_pattern.sh
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

SOURCE_SCRIPT="$SCRIPT_DIR/17.0.server_single_subject_sliding_confidence_distance.py"
CLEAN_EEG_ROOT="$PROJECT_ROOT/data/clean_EEG"
LOG_DIR="$SCRIPT_DIR/logs_confidence_distance"

# Slurm resources
JOB_PREFIX="ConfDist"
TIME_LIMIT="12:00:00"
NODES=1
NTASKS=1
CPUS_PER_TASK=4
MEMORY="16G"
ACCOUNT="ChenQi_13"

# ------------------------------------------------------------
# Use the Conda environment that is active when this script is run.
# Nothing is hard-coded here.
# ------------------------------------------------------------
CURRENT_CONDA_ENV="${CONDA_DEFAULT_ENV:-}"

if [[ -z "$CURRENT_CONDA_ENV" ]]; then
    echo "[ERROR] No active Conda environment detected."
    echo "Activate the environment you currently use for decoding first, then rerun:"
    echo "  conda activate <your-env>"
    echo "  bash run_all_pattern.sh"
    exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "[ERROR] conda command is not available in the current shell."
    exit 1
fi

CONDA_BASE="$(conda info --base)"
CONDA_SH="$CONDA_BASE/etc/profile.d/conda.sh"

if [[ ! -f "$CONDA_SH" ]]; then
    echo "[ERROR] Cannot find conda initialization script: $CONDA_SH"
    exit 1
fi

if [[ ! -f "$SOURCE_SCRIPT" ]]; then
    echo "[ERROR] Missing 17.0 script: $SOURCE_SCRIPT"
    exit 1
fi

if [[ ! -d "$CLEAN_EEG_ROOT" ]]; then
    echo "[ERROR] clean_EEG directory does not exist: $CLEAN_EEG_ROOT"
    exit 1
fi

mkdir -p "$LOG_DIR"

mapfile -t SUBJECTS < <(
    find "$CLEAN_EEG_ROOT" -mindepth 1 -maxdepth 1 -type d -name 'sub*' \
        -exec basename {} \; \
        | grep -E '^sub[0-9]+$' \
        | sort -V
)

if [[ ${#SUBJECTS[@]} -eq 0 ]]; then
    echo "[ERROR] No subject directories found under: $CLEAN_EEG_ROOT"
    exit 1
fi

echo "============================================================"
echo "Submit all 17.0 sliding confidence-distance jobs"
echo "Project root : $PROJECT_ROOT"
echo "EEG root     : $CLEAN_EEG_ROOT"
echo "17.0 script  : $SOURCE_SCRIPT"
echo "Conda env    : $CURRENT_CONDA_ENV"
echo "Subjects     : ${#SUBJECTS[@]}"
echo "Log dir      : $LOG_DIR"
echo "============================================================"

submitted=0

for subject in "${SUBJECTS[@]}"; do
    job_name="${JOB_PREFIX}_${subject}"

    echo "[SUBMIT] $subject"

    sbatch \
        --job-name="$job_name" \
        --output="$LOG_DIR/${job_name}_%j.out" \
        --error="$LOG_DIR/${job_name}_%j.err" \
        --time="$TIME_LIMIT" \
        --nodes="$NODES" \
        --ntasks="$NTASKS" \
        --cpus-per-task="$CPUS_PER_TASK" \
        --mem="$MEMORY" \
        --account="$ACCOUNT" \
        --export=ALL \
        --wrap="source '$CONDA_SH'; conda activate '$CURRENT_CONDA_ENV'; cd '$SCRIPT_DIR'; python3 '$SOURCE_SCRIPT' --subject '$subject'"

    submitted=$((submitted + 1))
done

echo "============================================================"
echo "Submitted $submitted jobs."
echo "Check queue with: squeue -u \$USER"
echo "Logs: $LOG_DIR"
echo "============================================================"
