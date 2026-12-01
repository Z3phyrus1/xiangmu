#!/bin/bash -l
# Submit the active discrete group sliding families.
# No single-subject/model job is generated. Existing numerical results are kept.
set -euo pipefail

ROOT=${GROUP_REPLOT_ROOT:-/home/ChenQi_13/xiangmu}
PY=${GROUP_REPLOT_PYTHON:-/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python}
CONDA_SH=${GROUP_REPLOT_CONDA_SH:-/home/ChenQi_13/miniconda3/etc/profile.d/conda.sh}
CONDA_ENV=${GROUP_REPLOT_CONDA_ENV:-/home/ChenQi_13/miniconda3/envs/decoding_env}
MAX_CONCURRENT=4
DRY_RUN=0

usage() {
    cat <<'HELP'
Usage: bash submit_all_sliding_group_replots.sh [--dry-run] [--max-concurrent N]
       [--project-root PATH] [--python PATH]

Default: 10 discrete group tasks. Standard and legacy-all branches of the
discrete modules run sequentially in one task. Sessions use all nine
lock/target conditions, including the existing within-discrete comparisons.
45/47 are appended only when their group.npz cache already exists; no model runs.
Missing scripts/OOF caches are recorded as SKIP without blocking other families.
--dry-run writes the task plan without querying Slurm or submitting jobs.
All updated plotters export directly into figures/group_sliding_category_comparison.
HELP
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        --max-concurrent|--project-root|--python)
            [[ $# -ge 2 ]] || { printf 'Missing value for %s\n' "$1" >&2; exit 2; }
            case "$1" in
                --max-concurrent) MAX_CONCURRENT=$2 ;;
                --project-root) ROOT=$2 ;;
                --python) PY=$2 ;;
            esac
            shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ "$MAX_CONCURRENT" =~ ^[1-9][0-9]*$ ]] || {
    printf '%s\n' '--max-concurrent must be a positive integer' >&2; exit 2;
}
[[ "$CONDA_ENV" == /* ]] || { printf 'Conda environment must be an absolute path\n' >&2; exit 2; }
[[ -d "$ROOT/scripts/py" ]] || { printf 'Missing project scripts/py: %s\n' "$ROOT" >&2; exit 2; }
ROOT=$(cd "$ROOT" && pwd -P)
BASE="$ROOT/scripts/py"
export GROUP_REPLOT_ROOT="$ROOT" GROUP_REPLOT_PYTHON="$PY"

if [[ "$DRY_RUN" == 0 ]]; then
    ACTIVE=$(squeue -a -h -r -u "${USER:-$(id -un)}" -o '%F|%j' |
        awk -F '|' '$2 ~ /^(group-replot|group-replot-v[0-9]+|group-replot-all|all-sliding-replot|group-sliding-replot)$/')
    if [[ -n "$ACTIVE" ]]; then
        printf 'Wait for active group replot jobs before writing the shared figure directory:\n%s\n' "$ACTIVE" >&2
        exit 1
    fi
fi

RUN_DIR=$(mktemp -d "$BASE/all_sliding_group_replot_$(date +%Y%m%d_%H%M%S)_XXXXXX")
mkdir -p "$RUN_DIR/logs" "$RUN_DIR/markers"
: > "$RUN_DIR/tasks.tsv"
: > "$RUN_DIR/tasks.txt"
printf 'category\tfamily\treason\n' > "$RUN_DIR/skips.tsv"
printf 'index\tcategory\tmode\tstatus\tscript\tcache\treason\n' > "$RUN_DIR/task_index.tsv"
TASK_COUNT=0
READY_COUNT=0
SKIP_COUNT=0
OPTIONAL_SKIPS=0

regression_cache() {
    local category=$1 metric=$2 candidate
    local cache_root="$ROOT/results/idi_c_${category}"
    for candidate in \
        "$cache_root/group_joint_bins_${metric}/group_idi_c_joint_bins_${metric}_results_${category}.npz" \
        "$cache_root/group_${metric}/group_idi_c_${metric}_results_${category}.npz" \
        "$cache_root/group/group_idi_c_cv_results_${category}.npz" \
        "$cache_root/group/group_idi_c_cv_results.npz" \
        "$cache_root/group_idi_c_cv_results.npz"; do
        if [[ -f "$candidate" ]]; then printf '%s\n' "$candidate"; return 0; fi
    done
    return 0
}

add_task() {
    local category=$1 mode=$2 script=$3 cache=${4:--} reason=- status=READY
    local metric= command_text legacy_command
    local -a run_command=("$PY" -u "$script")
    case "$(basename "$script")" in
        33.0.*) metric=R2_score ;;
        34.0.*) metric=explained_variance_score ;;
    esac
    if [[ -n "$metric" ]]; then
        mode=regression
        cache=$(regression_cache "$category" "$metric")
        if [[ -z "$cache" ]]; then
            cache=-; status=SKIP
            reason="Missing OOF cache for $category/$metric; refusing model refit"
        else
            run_command+=(--predictions-npz "$cache")
        fi
    fi
    if [[ ! -f "$script" ]]; then status=SKIP; reason="Missing group script: $script"; fi
    case "$mode" in
        all_standard|gate_standard) run_command+=(--load-data s1 r1 s2 --decode-type acc1 acc2 w1 --decode-method sliding) ;;
        session_standard) run_command+=(--decode-method sliding) ;;
        dotline) run_command+=(--load-data s1 s2 --decode-type acc1 acc2 w1 --direction dot_to_line line_to_dot) ;;
        cache_loso|cache_behavior) run_command+=(--project-root "$ROOT" --category "$category" --family "${mode#cache_}") ;;
    esac
    printf -v command_text '%q ' "${run_command[@]}"
    if [[ "$mode" == all_standard || "$mode" == session_standard ]]; then
        printf -v legacy_command '%q ' "$PY" -u "$script" --legacy-all
        command_text="$command_text ; THEN $legacy_command"
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$TASK_COUNT" "$category" "$mode" "$status" "$script" "$cache" "$reason" >> "$RUN_DIR/tasks.tsv"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$TASK_COUNT" "$category" "$mode" "$status" "$script" "$cache" "$reason" >> "$RUN_DIR/task_index.tsv"
    printf '%s\t%s\t%s\n' "$TASK_COUNT" "$status" "$command_text" >> "$RUN_DIR/tasks.txt"
    if [[ "$status" == READY ]]; then
        READY_COUNT=$((READY_COUNT + 1))
    else
        SKIP_COUNT=$((SKIP_COUNT + 1))
        printf '%s\t%s\t%s\n' "$category" "$mode" "$reason" >> "$RUN_DIR/skips.tsv"
        printf 'SKIP task %s: %s\n' "$TASK_COUNT" "$reason"
    fi
    TASK_COUNT=$((TASK_COUNT + 1))
}

single=(
    4.0.group_sliding_all_cluster.py
    8.0.group_sliding_session_compare_cluster.py
    12.0.group_sliding_confidence_conditioned_paired_ttest.py
    16.0.group_sliding_confidence_distance_cluster.py
    20.0.group_sliding_gateabs2_cluster.py
    24.0.group_sliding_confidence_by_difficulty_cluster.py
    33.0.group_idi_c_regression_R2_score.py
    34.0.group_idi_c_regression_explained_variance_score.py
    39.0.group_dot_line_cross_decoding_cluster.py
    43.0.group_dot_line_within_decoding_cluster.py
)
for category in discrete; do
    for script in "${single[@]}"; do
        mode=plain
        case "$script" in
            4.0.*) mode=all_standard ;;
            8.0.*) mode=session_standard ;;
            20.0.*) mode=gate_standard ;;
            39.0.*) mode=dotline ;;
        esac
        add_task "$category" "$mode" "$BASE/3.decoding_$category/$script"
    done
done
# all_standard/session_standard include --legacy-all sequentially in the same
# worker. Never run two branches of one module concurrently against shared roots.
for category in discrete; do
    for family in loso behavior; do
        case "$family" in
            loso) cache_root="$ROOT/results/group_dot_line_loso_$category" ;;
            behavior) cache_root="$ROOT/results/group_behavior_difficulty_$category" ;;
        esac
        cache=
        if [[ -d "$cache_root" ]]; then cache=$(find "$cache_root" -type f -name group.npz -print -quit); fi
        if [[ -n "$cache" ]]; then
            add_task "$category" "cache_$family" "$BASE/replot_additional_sliding_groups.py" "$cache"
        else
            reason="no cached group.npz under $cache_root; no $family model/analysis job generated"
            printf '%s\t%s\t%s\n' "$category" "$family" "$reason" >> "$RUN_DIR/skips.tsv"
            printf 'SKIP optional %s/%s: %s\n' "$category" "$family" "$reason"
            OPTIONAL_SKIPS=$((OPTIONAL_SKIPS + 1))
        fi
    done
done

{
    printf 'ROOT=%q\nPY=%q\nCONDA_SH=%q\nCONDA_ENV=%q\n' "$ROOT" "$PY" "$CONDA_SH" "$CONDA_ENV"
} > "$RUN_DIR/config.sh"
cat > "$RUN_DIR/run_groups.sh" <<'WORKER'
#!/bin/bash -l
#SBATCH --job-name=group-replot-all
#SBATCH --account=ChenQi_13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=100:00:00
set -eo pipefail
RUN_DIR=$1
source "$RUN_DIR/config.sh"
TASK_ID=${SLURM_ARRAY_TASK_ID:?Missing array task ID}
[[ "$TASK_ID" =~ ^[0-9]+$ ]] || { printf 'Invalid array task ID\n' >&2; exit 2; }
mkdir -p "$RUN_DIR/markers"
STATE=ERROR
finish() {
    local code=$?
    local done_count error_count skip_count
    trap - EXIT
    printf '%s\n' "$code" > "$RUN_DIR/markers/$TASK_ID.exit_code"
    printf '%s %s exit=%s\n' "$STATE" "$TASK_ID" "$code" > "$RUN_DIR/markers/$TASK_ID.$STATE"
    printf '%s task=%s exit=%s\n' "$STATE" "$TASK_ID" "$code"
    done_count=$(find "$RUN_DIR/markers" -type f -name '*.DONE' | wc -l)
    error_count=$(find "$RUN_DIR/markers" -type f -name '*.ERROR' | wc -l)
    skip_count=$(find "$RUN_DIR/markers" -type f -name '*.SKIP' | wc -l)
    printf 'OUTCOMES DONE=%s ERROR=%s SKIP=%s\n' "$done_count" "$error_count" "$skip_count"
    exit "$code"
}
trap finish EXIT
skip_task() {
    STATE=SKIP
    printf 'SKIP %s\n' "$*" | tee "$RUN_DIR/markers/$TASK_ID.reason"
    exit 0
}
IFS=$'\t' read -r index category mode planned script cache reason < <(sed -n "$((TASK_ID + 1))p" "$RUN_DIR/tasks.tsv")
[[ "$index" == "$TASK_ID" && -n "$script" ]] || { printf '[ERROR] No matching task record\n' >&2; exit 2; }
printf 'START task=%s category=%s mode=%s script=%s\n' "$TASK_ID" "$category" "$mode" "$script"
printf '%s\n' "$script" > "$RUN_DIR/markers/$TASK_ID.START"
if [[ "$planned" == SKIP ]]; then skip_task "$reason"; fi
if [[ ! -f "$script" ]]; then skip_task "Missing group script: $script"; fi
case "$mode" in
    regression|cache_loso|cache_behavior)
        if [[ "$cache" == - || ! -f "$cache" ]]; then
            skip_task "Missing planned cache; refusing model refit or new analysis: $cache"
        fi ;;
esac
# Conda activation scripts may reference unset variables; enable nounset afterwards.
source "$CONDA_SH"
conda activate "$CONDA_ENV"
set -u
export GROUP_REPLOT_ROOT="$ROOT" GROUP_REPLOT_PYTHON="$PY"
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$(dirname "$script")"
run_command=("$PY" -u "$script")
case "$mode" in
    regression)
        run_command+=(--predictions-npz "$cache")
        printf 'REUSE OOF %s\n' "$cache" ;;
    all_standard|gate_standard)
        run_command+=(--load-data s1 r1 s2 --decode-type acc1 acc2 w1 --decode-method sliding) ;;
    session_standard) run_command+=(--decode-method sliding) ;;
    dotline) run_command+=(--load-data s1 s2 --decode-type acc1 acc2 w1 --direction dot_to_line line_to_dot) ;;
    cache_loso|cache_behavior)
        run_command+=(--project-root "$ROOT" --category "$category" --family "${mode#cache_}") ;;
esac
failed=0
run_checked() {
    local code
    printf 'COMMAND '; printf '%q ' "$@"; printf '\n'
    if "$@"; then
        return 0
    else
        code=$?
        printf '[ERROR] task=%s command exit=%s: ' "$TASK_ID" "$code" >&2
        printf '%q ' "$@" >&2; printf '\n' >&2
        if [[ "$failed" == 0 ]]; then failed=$code; fi
    fi
    # Continue the other standard conditions and the historical branch.
    return 0
}
run_checked "${run_command[@]}"
if [[ "$mode" == all_standard || "$mode" == session_standard ]]; then
    run_checked "$PY" -u "$script" --legacy-all
fi
if [[ "$failed" != 0 ]]; then exit "$failed"; fi
STATE=DONE
WORKER

printf 'Tasks: %s total, %s ready, %s task skips, %s optional cache skips\n' \
    "$TASK_COUNT" "$READY_COUNT" "$SKIP_COUNT" "$OPTIONAL_SKIPS" | tee "$RUN_DIR/summary.txt"
printf 'Run directory: %s\nTask index: %s/task_index.tsv\n' "$RUN_DIR" "$RUN_DIR"
if [[ "$DRY_RUN" == 1 ]]; then
    printf 'DRY RUN: no Slurm query or submission; commands: %s/tasks.txt\n' "$RUN_DIR"
    exit 0
fi
if [[ "$READY_COUNT" == 0 ]]; then
    printf 'No ready group tasks; see %s/skips.tsv\n' "$RUN_DIR"
    exit 0
fi
printf 'Checking plot imports, helper versions and entry coverage before submission.\n'
"$PY" "$BASE/check_sliding_group_plot_style.py"
JOB_ID=$(sbatch --parsable --array="0-$((TASK_COUNT - 1))%$MAX_CONCURRENT" \
    --chdir="$RUN_DIR" --output="$RUN_DIR/logs/out_%A_%a.log" \
    --error="$RUN_DIR/logs/err_%A_%a.log" "$RUN_DIR/run_groups.sh" "$RUN_DIR")
JOB_ID=${JOB_ID%%;*}
[[ "$JOB_ID" =~ ^[0-9]+$ ]] || {
    printf 'Invalid sbatch response: %s; inspect %s\n' "$JOB_ID" "$RUN_DIR" >&2; exit 1;
}
printf '%s\n' "$JOB_ID" > "$RUN_DIR/job_id.txt"
pointer=$(mktemp "$BASE/.latest_all_sliding_group_replot_XXXXXX")
printf '%s\n' "$RUN_DIR" > "$pointer"
mv -- "$pointer" "$BASE/latest_all_sliding_group_replot_run.txt"
printf 'Submitted %s tasks. Job ID: %s\nLogs: %s/logs\n' "$TASK_COUNT" "$JOB_ID" "$RUN_DIR"
printf 'Inspect markers/*.DONE, *.ERROR, *.SKIP and *.exit_code for task outcomes.\n'
if QUEUE=$(squeue -h -r -j "$JOB_ID" -o '%i|%j|%T|%M|%R'); then
    printf 'JOBID|NAME|STATE|TIME|REASON\n%s\n' "$QUEUE"
else
    printf 'Submitted successfully; queue query failed. Check %s/logs\n' "$RUN_DIR" >&2
fi
