#!/bin/bash -l
# Generate with 48.1, submit one array element per person, then 49.0 afterok.
set -euo pipefail

case "${1:-}" in
    --help|-h)
        printf '%s\n' 'Usage: bash submit_r1_s2_dot_line_slurm.sh [--subjects sub21 sub22 ...]'
        printf '%s\n' 'Optional env: R1_S2_ROOT, R1_S2_PYTHON, R1_S2_PARALLEL=4, R1_S2_CPUS=4.'
        exit 0 ;;
    '') ;;
    --subjects)
        [[ $# -gt 1 ]] || { printf 'Missing subjects.\n' >&2; exit 2; }
        for subject in "${@:2}"; do
            [[ "$subject" =~ ^sub[0-9]+$ ]] || { printf 'Invalid subject: %s\n' "$subject" >&2; exit 2; }
        done ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
esac

ROOT=${R1_S2_ROOT:-/home/ChenQi_13/xiangmu}
PY=${R1_S2_PYTHON:-/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python}
PARALLEL=${R1_S2_PARALLEL:-4}
CPUS=${R1_S2_CPUS:-4}
[[ "$PARALLEL" =~ ^[1-9][0-9]*$ && "$CPUS" =~ ^[1-9][0-9]*$ ]] || {
    printf 'R1_S2_PARALLEL and R1_S2_CPUS must be positive integers.\n' >&2; exit 2;
}
[[ "$ROOT" = /* && "$PY" = /* && -x "$PY" && -d "$ROOT/scripts/py" ]] || {
    printf 'Need an absolute project directory and executable Python path.\n' >&2; exit 1;
}
BASE="$ROOT/scripts/py"
CODE="$BASE/3.decoding_discrete"
FILES=(48.0.single_subject_r1_s2_dot_line.py 48.1.generate_jobs_r1_s2_dot_line.py
       49.0.group_r1_s2_dot_line_cluster.py 38.0.single_subject_dot_line_cross_decoding.py
       temporal_group.py common_settings.py utils.py eeg_baseline.py)
for file in "${FILES[@]}"; do
    [[ -s "$CODE/$file" ]] || { printf 'Missing runtime file: %s\n' "$CODE/$file" >&2; exit 1; }
done
for command in sbatch squeue sha256sum; do
    command -v "$command" >/dev/null || { printf 'Command not found: %s\n' "$command" >&2; exit 1; }
done
LOCK="$BASE/.r1_s2_dot_line_submit.lock"
mkdir "$LOCK" 2>/dev/null || { printf 'Another R1/S2 submission is being prepared: %s\n' "$LOCK" >&2; exit 1; }
trap 'rmdir "$LOCK"' EXIT

check_active() {
    local queue active
    if ! queue=$(squeue -a -h -r -u "${USER:-$(id -un)}" -o '%i|%j'); then
        printf 'Could not check active jobs; submission stopped.\n' >&2; return 1
    fi
    active=$(printf '%s\n' "$queue" | awk -F '|' '$2 ~ /^r1s2-dl-(single|group)$/')
    if [[ -n "$active" ]]; then
        printf 'Wait for the active R1/S2 batch before writing the same results:\n%s\n' "$active" >&2
        return 1
    fi
}
check_active
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
printf 'Checking decoding Python and required APIs.\n'
"$PY" -c 'import inspect,sys,numpy,pandas,scipy,sklearn,matplotlib,joblib,mne; from mne.decoding import GeneralizingEstimator; from mne.stats import combine_adjacency,permutation_cluster_1samp_test; assert "copy" in inspect.signature(mne.BaseEpochs.get_data).parameters, "This decoder needs MNE with Epochs.get_data(copy=...), e.g. MNE >= 1.6; check the selected Python/environment"; print("Runtime OK: " + sys.executable + "; MNE " + mne.__version__)'

RUN=$(mktemp -d "$BASE/r1_s2_dot_line_run_$(date +%Y%m%d_%H%M%S)_XXXXXX")
BUNDLE="$RUN/bundle"
mkdir -p "$RUN/runtime" "$RUN/logs" "$RUN/markers"
printf 'Preparing run: %s\n' "$RUN"
for file in "${FILES[@]}"; do cp -- "$CODE/$file" "$RUN/runtime/$file"; done
(cd "$RUN/runtime" && sha256sum -- "${FILES[@]}" > SHA256SUMS.txt)
"$PY" "$RUN/runtime/48.0.single_subject_r1_s2_dot_line.py" --help > "$RUN/preflight_single.log"
"$PY" "$RUN/runtime/49.0.group_r1_s2_dot_line_cluster.py" --help > "$RUN/preflight_group.log"
if "$PY" "$RUN/runtime/48.1.generate_jobs_r1_s2_dot_line.py" \
        --project-root "$ROOT" --output-dir "$BUNDLE" --n-jobs "$CPUS" "$@" \
        > "$RUN/generation.log" 2>&1; then
    cat "$RUN/generation.log"
else
    cat "$RUN/generation.log" >&2; exit 1
fi
[[ -s "$BUNDLE/jobs.txt" && -s "$BUNDLE/subjects.json" ]] || {
    printf 'Generator did not produce jobs.txt and subjects.json.\n' >&2; exit 1;
}
N=0
while IFS= read -r script; do
    [[ "$script" =~ ^proc_sub[0-9]+_r1_to_s2_w1_dot_line_discrete\.sh$ && -s "$BUNDLE/$script" ]] || {
        printf 'Invalid or missing generated task: %s\n' "$script" >&2; exit 1;
    }
    printf '%s\n' "$script" >> "$RUN/single_tasks.txt"
    N=$((N + 1))
done < "$BUNDLE/jobs.txt"
[[ "$N" -gt 0 ]] || { printf 'No single-subject tasks generated.\n' >&2; exit 1; }
(cd "$BUNDLE" && sha256sum -- *.py proc_sub*.sh subjects.json jobs.txt > SHA256SUMS.txt)

for stage in single group; do
    {
        printf '#!/bin/bash -l\nset -euo pipefail\n'
        printf 'RUN=%q\nROOT=%q\nPY=%q\nSTAGE=%q\n' "$RUN" "$ROOT" "$PY" "$stage"
        cat <<'WORKER'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "$STAGE" == single ]]; then
    INDEX=${SLURM_ARRAY_TASK_ID:?Missing SLURM_ARRAY_TASK_ID}
    [[ "$INDEX" =~ ^[0-9]+$ ]] || { printf 'Invalid array index.\n' >&2; exit 2; }
    MARKER="$RUN/markers/single_$INDEX"
else
    MARKER="$RUN/markers/group"
fi
rm -f -- "$MARKER.done" "$MARKER.failed"
finish() {
    local code=$?
    printf '%s\n' "$code" > "$MARKER.exitcode"
    if [[ "$code" -eq 0 ]]; then
        printf 'DONE %s\n' "$STAGE" | tee "$MARKER.done"
    else
        printf 'FAILED %s exit=%s\n' "$STAGE" "$code" | tee "$MARKER.failed" >&2
    fi
}
trap finish EXIT
if [[ "$STAGE" == single ]]; then
    script=$(sed -n "$((INDEX + 1))p" "$RUN/single_tasks.txt")
    [[ "$script" =~ ^proc_sub[0-9]+_r1_to_s2_w1_dot_line_discrete\.sh$ && -f "$RUN/bundle/$script" ]] || {
        printf 'Missing selected single task.\n' >&2; exit 1;
    }
    cd -- "$RUN/bundle"
    sha256sum -c SHA256SUMS.txt >/dev/null
    printf 'START single %s %s\n' "$INDEX" "$script"
    custom="decode_${script#proc_}"
    custom="${custom%.sh}.py"
    "$PY" -u "$custom"
else
    (cd "$RUN/bundle" && sha256sum -c SHA256SUMS.txt >/dev/null)
    cd -- "$RUN/runtime"
    sha256sum -c SHA256SUMS.txt >/dev/null
    printf 'START group 49.0\n'
    "$PY" -u 49.0.group_r1_s2_dot_line_cluster.py --project-root "$ROOT" \
        --cohort "$RUN/bundle/subjects.json"
fi
WORKER
    } > "$RUN/run_${stage}.sh"
done
check_active
SINGLE=$(sbatch --parsable --job-name=r1s2-dl-single --array="0-$((N - 1))%$PARALLEL" \
    --account=ChenQi_13 --nodes=1 --ntasks=1 --cpus-per-task="$CPUS" --mem-per-cpu=5G \
    --time=100:00:00 --chdir="$BUNDLE" --output="$RUN/logs/single_%A_%a.out" \
    --error="$RUN/logs/single_%A_%a.err" "$RUN/run_single.sh")
SINGLE=${SINGLE%%;*}
[[ "$SINGLE" =~ ^[0-9]+$ ]] || { printf 'Invalid single-array Job ID.\n' >&2; exit 1; }
printf 'single=%s\n' "$SINGLE" > "$RUN/job_ids.txt"
printf '%s\n' "$SINGLE" > "$RUN/single_job_id.txt"
printf '%s\n' "$RUN" > "$BASE/latest_r1_s2_dot_line_run.txt"
if ! GROUP=$(sbatch --parsable --job-name=r1s2-dl-group --dependency="afterok:$SINGLE" \
    --account=ChenQi_13 --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=16G \
    --time=100:00:00 --chdir="$RUN/runtime" --output="$RUN/logs/group_%j.out" \
    --error="$RUN/logs/group_%j.err" "$RUN/run_group.sh"); then
    printf 'Group submission failed. Single array %s is already submitted.\nRun: %s\n' "$SINGLE" "$RUN" >&2
    exit 1
fi
GROUP=${GROUP%%;*}
[[ "$GROUP" =~ ^[0-9]+$ ]] || { printf 'Invalid group Job ID; single-array ID is recorded.\n' >&2; exit 1; }
printf 'group=%s\n' "$GROUP" >> "$RUN/job_ids.txt"
printf '%s\n' "$GROUP" > "$RUN/group_job_id.txt"
printf 'Submitted %s subjects, max %s concurrent, %s CPUs each.\n' "$N" "$PARALLEL" "$CPUS"
printf 'Single Job ID: %s\nGroup Job ID (afterok): %s\n' "$SINGLE" "$GROUP"
printf 'Generated Python/shell: %s\nLogs: %s/logs\n' "$BUNDLE" "$RUN"
printf 'Run record: %s/latest_r1_s2_dot_line_run.txt\n' "$BASE"
