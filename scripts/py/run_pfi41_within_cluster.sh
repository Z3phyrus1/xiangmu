#!/bin/bash -l
# Submit the discrete-only PFI group analysis from the current source.
set -euo pipefail
ROOT=${PFI41_ROOT:-/home/ChenQi_13/xiangmu}
PY=${PFI41_PYTHON:-/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python}
CONDA_SETUP=${PFI41_CONDA_SETUP:-/home/ChenQi_13/miniconda3/etc/profile.d/conda.sh}
BASE="$ROOT/scripts/py"
[[ -x "$PY" && -f "$CONDA_SETUP" ]] || {
    printf 'Missing Python or Conda initialization.\n' >&2
    exit 1
}
cd "$ROOT"

ACTIVE=$(squeue -a -h -r -u "${USER:-$(id -un)}" -o '%F|%j' |
    awk -F '|' '$2 ~ /^(group-pfi-within|group-pfi-v3|conf-ge-pfi)$/')
[[ -z "$ACTIVE" ]] || {
    printf 'A PFI group job is already active; wait before submitting again:\n%s\n' "$ACTIVE" >&2
    exit 1
}

# Validate imports, deferred 40.0 core, cohorts and file availability without
# invoking 41.0 main(), which clears old group outputs before its computation.
"$PY" - "$ROOT" <<'PYTHON'
import importlib.util
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve()
folder = root / 'scripts/py/3.decoding_discrete'
sys.path.insert(0, str(folder))
path = folder / '41.0.group_confidence_pfi_stage_topomaps.py'
spec = importlib.util.spec_from_file_location('_pfi41_preflight', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
core = module.core()
for category in ('discrete',):
    cohort = root / 'scripts/py' / ('bash_confidence_pfi_stages_stage1_' + category) / 'subjects.json'
    manifest = module.read_manifest(cohort, category)
    source = root / 'results' / ('confidence_pfi_three_stage_' + category)
    if not source.is_dir():
        raise FileNotFoundError(str(source))
    missing = [str(core.subject_path(source, name, category)) for name in manifest['subjects']
               if not core.subject_path(source, name, category).is_file()]
    if missing:
        raise FileNotFoundError('Missing subject PFI archives: ' + '; '.join(missing))
    print('Preflight {}: {} declared subjects; imports and file availability OK'.format(
        category, len(manifest['subjects'])))
PYTHON

WORK=$(mktemp -d "$BASE/pfi41_replot_$(date +%Y%m%d_%H%M%S)_XXXXXX")
mkdir -p "$WORK/logs"
{
    printf '#!/bin/bash -l\n'
    printf '#SBATCH --job-name=group-pfi-within\n#SBATCH --account=ChenQi_13\n'
    printf '#SBATCH --nodes=1\n#SBATCH --ntasks=1\n#SBATCH --cpus-per-task=1\n'
    printf '#SBATCH --mem=16G\n#SBATCH --time=100:00:00\n'
    printf 'set -eo pipefail\n'
    printf 'ROOT=%q\nPY=%q\nCONDA_SETUP=%q\n' "$ROOT" "$PY" "$CONDA_SETUP"
    cat <<'TASK'
source "$CONDA_SETUP"
conda activate "$(dirname -- "$(dirname -- "$PY")")"
set -u
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$ROOT/scripts/py/3.decoding_discrete"
printf 'START confidence_pfi_stage_discrete\n'
"$PY" -u 41.0.group_confidence_pfi_stage_topomaps.py \
    --project-root "$ROOT" --n-permutations 10000 --seed 12345 --alpha 0.05
printf 'DONE confidence_pfi_stage_discrete\n'
TASK
} > "$WORK/run41.sh"
JOB_ID=$(sbatch --parsable --chdir="$BASE/3.decoding_discrete" \
    --output="$WORK/logs/out_%j.log" --error="$WORK/logs/err_%j.log" "$WORK/run41.sh")
JOB_ID=${JOB_ID%%;*}
[[ "$JOB_ID" =~ ^[0-9]+$ ]] || {
    printf 'Invalid Job ID: %s\nLogs: %s/logs\n' "$JOB_ID" "$WORK" >&2
    exit 1
}
printf '%s\n' "$JOB_ID" > "$WORK/job_id.txt"
printf '%s\n' "$WORK" > "$BASE/latest_pfi41_replot_run.txt"
printf 'Submitted one discrete PFI group job: %s\nLogs: %s/logs\n' "$JOB_ID" "$WORK"
printf 'The original group result directory and PNG/PDF paths will be overwritten.\n'
