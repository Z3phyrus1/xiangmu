#!/bin/bash -l
# Submit the current discrete sliding groups, followed by a separate PFI task.
set -euo pipefail
ROOT=${GROUP_REPLOT_ROOT:-/home/ChenQi_13/xiangmu}
BASE="$ROOT/scripts/py"
PY=${GROUP_REPLOT_PYTHON:-/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python}
for option in "$@"; do
    case "$option" in
        --dry-run|--help|-h) exec bash "$BASE/submit_all_sliding_group_replots.sh" "$@" ;;
    esac
done
WORK=$(mktemp -d "$BASE/group_style_v3_$(date +%Y%m%d_%H%M%S)_XXXXXX")
bash "$BASE/submit_all_sliding_group_replots.sh" "$@" | tee "$WORK/sliding_submission.log"
if [[ -s "$BASE/latest_all_sliding_group_replot_run.txt" ]]; then
    SLIDING_RUN=$(cat "$BASE/latest_all_sliding_group_replot_run.txt")
    printf '%s\n' "$SLIDING_RUN" > "$WORK/sliding_run.txt"
fi
printf '%s\n' "$WORK" > "$BASE/latest_group_style_v3_run.txt"
PFI41_ROOT="$ROOT" PFI41_PYTHON="$PY" \
    bash "$BASE/run_pfi41_within_cluster.sh" | tee "$WORK/pfi_submission.log"
PFI_RUN=$(cat "$BASE/latest_pfi41_replot_run.txt")
cp -- "$PFI_RUN/job_id.txt" "$WORK/pfi_job_id.txt"
printf '%s\n' "$PFI_RUN" > "$WORK/pfi_run.txt"
printf 'Discrete sliding and PFI group jobs submitted.\nRun: %s\n' "$WORK"
