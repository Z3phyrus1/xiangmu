#!/bin/bash -l
set -eo pipefail

if [[ "${1:-}" == --worker ]]; then
    root=$2
    python=$3
    conda_setup=$4
    release=$5
    case "${SLURM_ARRAY_TASK_ID:-}" in
        0) lock=s1 ;;
        1) lock=r1 ;;
        *) printf 'Unexpected SLURM_ARRAY_TASK_ID: %s\n' "${SLURM_ARRAY_TASK_ID:-unset}" >&2
           exit 2 ;;
    esac
    source "$conda_setup"
    conda activate "$(dirname "$(dirname "$python")")"
    set -u
    export MPLBACKEND=Agg
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    printf 'START %s_to_s2 (discrete)\n' "$lock"
    "$python" -X utf8 -u "$release/confidence_haufe_stages.py" \
        --project-root "$root" --category discrete --train-lock "$lock"
    printf 'DONE %s_to_s2\n' "$lock"
    exit 0
fi

set -u
if [[ $# -ne 2 ]]; then
    printf 'Usage: bash %s PROJECT_ROOT DECODING_PYTHON\n' "$0" >&2
    exit 2
fi

release=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
cd "$1"
root=$(pwd -P)
python=$2
conda_setup=${HAUFE_CONDA_SETUP:-/home/ChenQi_13/miniconda3/etc/profile.d/conda.sh}
account=${HAUFE_SLURM_ACCOUNT:-ChenQi_13}
base="$root/scripts/py"
[[ -x "$python" && -f "$conda_setup" ]] || {
    printf 'Check Python and Conda setup: %s, %s\n' "$python" "$conda_setup" >&2
    exit 1
}
if [[ -f "$release/SHA256SUMS.txt" ]]; then
    (cd "$release" && sha256sum -c SHA256SUMS.txt)
fi

active=$(squeue -h -u "${USER:-$(id -un)}" -n haufe-stages -o '%i %T')
if [[ -n "$active" ]]; then
    printf 'Haufe jobs already active:\n%s\n' "$active" >&2
    exit 1
fi

(
    set +u
    source "$conda_setup"
    conda activate "$(dirname "$(dirname "$python")")"
    "$python" -X utf8 - "$root" "$release" <<'PY'
from pathlib import Path
import sys

root, release = map(Path, sys.argv[1:])
sys.path.insert(0, str(release))
import confidence_haufe_stages as haufe

behavior = root / "data" / "behavior_for_behavior"
for category in haufe.CATEGORIES:
    core = haufe.load_core(category)
    with core._input_modules(root) as adapter:
        for name in (adapter.CS.BEHAVIOR_FILENAME, adapter.CS.FIT_PAR_FILENAME):
            if not (behavior / name).is_file():
                raise FileNotFoundError(behavior / name)
    pfi_sources = haufe.cohort_sources(core, root, None)
    for _, path in pfi_sources:
        if not path.is_file():
            raise FileNotFoundError(path)
    eeg_subjects = haufe.cohort_sources(core, root, None, "r1")
    print(f"Preflight {category}: {len(pfi_sources)} S1 PFI archives, "
          f"{len(eeg_subjects)} EEG subject directories for R1")
PY
)

run=$(mktemp -d "$base/haufe_stages_run_$(date +%Y%m%d_%H%M%S)_XXXXXX")
mkdir -p "$run/logs"
printf 'array_id\tdirection\tcategories\n0\tS1->S2\tdiscrete\n1\tR1->S2\tdiscrete\n' \
    > "$run/task_index.tsv"
job_id=$(sbatch --parsable --array=0-1 --job-name=haufe-stages --account="$account" \
    --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=16G --time=100:00:00 \
    --chdir="$root" --output="$run/logs/out_%A_%a.log" --error="$run/logs/err_%A_%a.log" \
    "$release/submit_confidence_haufe_stages_slurm.sh" --worker "$root" "$python" "$conda_setup" "$release")
job_id=${job_id%%;*}
[[ "$job_id" =~ ^[0-9]+$ ]] || { printf 'Unexpected job ID: %s\n' "$job_id" >&2; exit 1; }
printf '%s\n' "$job_id" > "$run/job_id.txt"
printf '%s\n' "$run" > "$base/latest_haufe_stages_run.txt"
printf 'Submitted %s_0 (S1->S2) and %s_1 (R1->S2). Each task analyzes discrete.\n' "$job_id" "$job_id"
printf 'Logs: %s/logs\nTask index: %s/task_index.tsv\n' "$run" "$run"
