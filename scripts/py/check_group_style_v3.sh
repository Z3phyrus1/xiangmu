#!/bin/bash
# Read-only progress/log viewer for the discrete sliding and PFI groups.
set -u
ROOT=${GROUP_REPLOT_ROOT:-/home/ChenQi_13/xiangmu}
BASE="$ROOT/scripts/py"
POINTER="$BASE/latest_group_style_v3_run.txt"

show_debug() {
    local newest= candidate
    for candidate in "$BASE"/group_style_v3_submit_debug_*.log; do
        [[ -f "$candidate" ]] || continue
        if [[ -z "$newest" || "$candidate" -nt "$newest" ]]; then
            newest=$candidate
        fi
    done
    if [[ -n "$newest" ]]; then
        printf '\n=== LATEST SUBMISSION LOG: %s ===\n' "$newest"
        tail -n 60 "$newest"
    else
        printf 'No submission debug log exists yet in: %s\n' "$BASE"
    fi
}

if [[ ! -s "$POINTER" ]]; then
    printf 'Run record has not been created: %s\n' "$POINTER"
    printf 'Submission may not have started, or a startup check stopped it.\n'
    show_debug
    exit 1
fi
RUN=$(head -n 1 "$POINTER")
if [[ -z "$RUN" || ! -d "$RUN" ]]; then
    printf 'Recorded run directory does not exist: %s\n' "$RUN"
    show_debug
    exit 1
fi

SLIDING_RUN=
SLIDING_ID=
PFI_ID=
PFI_RUN=$RUN
SLIDING_TOTAL=0
if [[ -s "$RUN/sliding_run.txt" ]]; then
    SLIDING_RUN=$(head -n 1 "$RUN/sliding_run.txt")
fi
if [[ -f "$RUN/sliding_submission.log" ]]; then
    SLIDING_ID=$(awk '/^Submitted [0-9]+ tasks\. Job ID:/ {id=$NF} END {print id}' \
        "$RUN/sliding_submission.log")
    if [[ -z "$SLIDING_RUN" ]]; then
        SLIDING_RUN=$(sed -n 's|^Logs: \(.*\)/logs$|\1|p' "$RUN/sliding_submission.log" | tail -n 1)
    fi
fi
if [[ -n "$SLIDING_RUN" && -s "$SLIDING_RUN/job_id.txt" ]]; then
    SLIDING_ID=$(head -n 1 "$SLIDING_RUN/job_id.txt")
fi
if [[ -n "$SLIDING_RUN" && -s "$SLIDING_RUN/tasks.tsv" ]]; then
    SLIDING_TOTAL=$(wc -l < "$SLIDING_RUN/tasks.tsv")
fi
if [[ -s "$RUN/pfi_run.txt" ]]; then
    PFI_RUN=$(head -n 1 "$RUN/pfi_run.txt")
fi
if [[ -s "$RUN/pfi_job_id.txt" ]]; then
    PFI_ID=$(head -n 1 "$RUN/pfi_job_id.txt")
fi
case "$SLIDING_ID" in ''|*[!0-9]*) SLIDING_ID= ;; esac
case "$PFI_ID" in ''|*[!0-9]*) PFI_ID= ;; esac
printf 'Run: %s\nSliding Job ID: %s\nPFI Job ID: %s\n' \
    "$RUN" "${SLIDING_ID:-not recorded}" "${PFI_ID:-not recorded}"

printf '\n=== QUEUE ===\n'
if [[ -n "$SLIDING_ID" || -n "$PFI_ID" ]]; then
    if ALL_QUEUE=$(squeue -a -h -r -u "${USER:-$(id -un)}" -o '%F|%i|%j|%T|%M|%R' 2>&1); then
        QUEUE=$(printf '%s\n' "$ALL_QUEUE" | awk -F '|' -v a="$SLIDING_ID" -v b="$PFI_ID" \
            '(a!="" && $1==a) || (b!="" && $2==b)')
        if [[ -n "$QUEUE" ]]; then
            printf 'ARRAY_ID|JOBID|NAME|STATE|TIME|REASON\n%s\n' "$QUEUE"
            printf '\n=== ACTIVE STATE COUNTS ===\n'
            printf '%s\n' "$QUEUE" | awk -F '|' '{print $4}' | sort | uniq -c
        else
            printf 'No active jobs found for recorded IDs. Check DONE markers and errors below.\n'
        fi
    else
        printf 'Queue query failed; showing local logs anyway:\n%s\n' "$ALL_QUEUE"
    fi
else
    printf 'No Job IDs recorded yet; submission is incomplete.\n'
fi

SLIDING_DONE=0
PFI_DONE=0
if [[ -n "$SLIDING_RUN" && -d "$SLIDING_RUN/logs" && -n "$SLIDING_ID" ]]; then
    for file in "$SLIDING_RUN"/logs/out_"$SLIDING_ID"_*.log; do
        [[ -f "$file" ]] || continue
        if grep -q '^DONE ' "$file"; then SLIDING_DONE=$((SLIDING_DONE + 1)); fi
    done
fi
if [[ -n "$PFI_ID" ]]; then
    for file in "$PFI_RUN/logs/out_${PFI_ID}.log" "$PFI_RUN/logs/pfi_${PFI_ID}.out"; do
        if [[ -f "$file" ]] && grep -q '^DONE confidence_pfi_stage_' "$file"; then
            PFI_DONE=1
        fi
    done
fi
printf '\n=== COMPLETED SCRIPTS ===\nSliding: %d / %d\nPFI: %d / 1\nTotal: %d / %d\n' \
    "$SLIDING_DONE" "$SLIDING_TOTAL" "$PFI_DONE" "$((SLIDING_DONE + PFI_DONE))" "$((SLIDING_TOTAL + 1))"
printf 'DONE means the script exited normally; condition-level errors still matter.\n'

printf '\n=== ERROR MATCHES ===\n'
ERRORS=0
show_errors() {
    local file=$1
    [[ -f "$file" ]] || return 0
    if grep -HnE 'Traceback|\[ERROR\]|Error:|unbound variable|oom-kill|Out Of Memory|Killed|CANCELLED|TIME LIMIT' "$file"; then
        ERRORS=$((ERRORS + 1))
    fi
}
if [[ -n "$SLIDING_RUN" && -d "$SLIDING_RUN/logs" && -n "$SLIDING_ID" ]]; then
    for file in "$SLIDING_RUN"/logs/out_"$SLIDING_ID"_*.log "$SLIDING_RUN"/logs/err_"$SLIDING_ID"_*.log; do
        show_errors "$file"
    done
fi
if [[ -n "$PFI_ID" ]]; then
    show_errors "$PFI_RUN/logs/out_${PFI_ID}.log"
    show_errors "$PFI_RUN/logs/err_${PFI_ID}.log"
    show_errors "$PFI_RUN/logs/pfi_${PFI_ID}.out"
    show_errors "$PFI_RUN/logs/pfi_${PFI_ID}.err"
fi
if [[ "$ERRORS" == 0 ]]; then printf 'No matching error lines found so far.\n'; fi
printf '\n=== LOG LOCATIONS ===\n'
printf 'Submission log: %s/sliding_submission.log\nPFI logs: %s/logs\n' "$RUN" "$PFI_RUN"
if [[ -n "$SLIDING_RUN" ]]; then
    printf 'Sliding logs: %s/logs\nTask index: %s/task_index.tsv\n' "$SLIDING_RUN" "$SLIDING_RUN"
fi
if [[ -z "$SLIDING_ID" || -z "$PFI_ID" ]]; then
    printf '\nSubmission is incomplete.\n'
    show_debug
fi
