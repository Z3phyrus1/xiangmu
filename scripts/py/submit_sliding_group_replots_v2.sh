#!/bin/bash -l
# Compatibility entry for the current discrete sliding group scheduler.
set -euo pipefail
BASE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [[ "${1:-}" == --include-legacy ]]; then
    printf 'The active group workflow now selects discrete only.\n'
    shift
fi
exec bash "$BASE/submit_all_sliding_group_replots.sh" "$@"
