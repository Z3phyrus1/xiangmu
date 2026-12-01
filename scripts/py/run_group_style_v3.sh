#!/bin/bash -l
# Compatibility entry for the current discrete sliding/PFI group workflow.
set -u
ROOT=${GROUP_REPLOT_ROOT:-/home/ChenQi_13/xiangmu}
BASE="$ROOT/scripts/py"
[[ -d "$BASE" ]] || { printf 'Missing scripts directory: %s\n' "$BASE" >&2; exit 1; }
LOG="$BASE/group_style_v3_submit_debug_$(date +%Y%m%d_%H%M%S)_$$.log"
printf 'Starting discrete group replots.\nLog: %s\n' "$LOG"
bash "$BASE/submit_sliding_group_replots_v3.sh" "$@" > "$LOG" 2>&1
RC=$?
printf '\nExit code: %s\nDebug log: %s\n\n' "$RC" "$LOG"
tail -n 100 "$LOG"
exit "$RC"
