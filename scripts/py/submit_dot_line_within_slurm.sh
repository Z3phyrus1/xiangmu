#!/bin/bash -l
# Generate the four discrete w1 conditions, followed by one group task.
set -euo pipefail

REUSE=0
case "${1:-}" in
    '') ;;
    --reuse) REUSE=1 ;;
    --help|-h)
        echo 'Usage: bash submit_dot_line_within_slurm.sh [--reuse]'
        echo 'Optional env: DOT_LINE_WITHIN_ROOT, DOT_LINE_WITHIN_PYTHON, DOT_LINE_WITHIN_PARALLEL (default 4).'
        echo '--reuse validates and reuses the original generator jobs.txt and customized sources.'
        exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { echo 'Only --reuse is accepted.' >&2; exit 2; }
ROOT=${DOT_LINE_WITHIN_ROOT:-/home/ChenQi_13/xiangmu}
PY=${DOT_LINE_WITHIN_PYTHON:-/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python}
PARALLEL=${DOT_LINE_WITHIN_PARALLEL:-4}
[[ "$PARALLEL" =~ ^[1-9][0-9]*$ ]] || { echo 'DOT_LINE_WITHIN_PARALLEL must be positive.' >&2; exit 2; }
BASE="$ROOT/scripts/py"
[[ -d "$BASE" && -x "$PY" ]] || { echo 'Missing project scripts/py or executable Python.' >&2; exit 1; }
export DOT_LINE_WITHIN_ROOT="$ROOT" DOT_LINE_WITHIN_PYTHON="$PY"
LOCK="$BASE/.dot_line_within_submit.lock"
mkdir "$LOCK" 2>/dev/null || { echo 'Another dot-line-within submission is being prepared.' >&2; exit 1; }
trap 'rmdir "$LOCK"' EXIT

check_active() {
    local active
    active=$(squeue -a -h -r -u "${USER:-$(id -un)}" -o '%F|%j' |
        awk -F '|' '$2 ~ /^(conf-ge-|sourcechecked|source-checked|group-replot|group-style|group-pfi|dl-within-(single|group))/')
    if [[ -n "$active" ]]; then
        printf 'Wait for active source-checked, plotting or within-domain jobs:\n%s\n' "$active" >&2
        return 1
    fi
}
check_active
for category in discrete; do
    [[ -f "$BASE/3.decoding_$category/43.0.group_dot_line_within_decoding_cluster.py" ]] || {
        echo "Missing 43.0 for $category" >&2; exit 1;
    }
done
RUN=$(mktemp -d "$BASE/dot_line_within_run_$(date +%Y%m%d_%H%M%S)_XXXXXX")
mkdir -p "$RUN/logs" "$RUN/markers"
echo "Preparing $RUN"
if "$PY" - "$ROOT" "$RUN" "$REUSE" <<'PYTHON' > "$RUN/prepare.log" 2>&1
import importlib.util
from pathlib import Path
import re
import sys

root, run, reuse = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3] == '1'
base = root / 'scripts/py'
generators = []
for category in ('discrete',):
    path = base / ('3.decoding_' + category) / '42.1.generate_jobs_dot_line_within_decoding.py'
    spec = importlib.util.spec_from_file_location('within_submit_' + category, path)
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    locks, targets, domains = g._validate_configuration()
    if set(locks) != {'s1', 's2'} or tuple(targets) != ('w1',) or set(domains) != {'dot', 'line'}:
        raise ValueError('The discrete generator must select exactly s1/s2, w1 and dot/line')
    if Path(g.PROJECT_ROOT).resolve() != root or g.CATEGORY != category:
        raise ValueError('Generator project root/category differs from requested project')
    if g.node != 1 or g.ntasks_per_node != 1 or g.account != 'ChenQi_13':
        raise ValueError('Unsupported resource configuration: one node/task and ChenQi_13 account required')
    output = Path(g.scripts_folder).resolve()
    if not reuse and output.exists():
        raise FileExistsError(f'{output} already exists; use --reuse to retain original jobs/sources')
    if reuse and not output.is_dir():
        raise FileNotFoundError(f'--reuse needs an existing generated folder: {output}')
    resources = (str(g.n_jobs), str(g.mem) + 'G', g.wall_time, g.account)
    generators.append((category, g, output, resources))

tasks = []
for category, g, output, resources in generators:
    if not reuse:
        names = g.discover_subjects(g.CLEAN_EEG_ROOT, g.subjects)
        actual = Path(g.generate_subject_bundle(names)).resolve()
        if actual != output:
            raise ValueError('Generator returned an unexpected scripts_folder')
    for dependency in ('common_settings.py', 'utils.py', 'eeg_baseline.py'):
        if not (output / dependency).is_file():
            raise FileNotFoundError(output / dependency)
    names = (output / 'jobs.txt').read_text(encoding='utf-8-sig').splitlines()
    if not names or len(set(names)) != len(names):
        raise ValueError(f'Empty or duplicate jobs.txt: {output}')
    subjects = {}
    for name in names:
        match = re.fullmatch(r'proc_(sub\d+)_(s1|s2)_w1_(dot|line)_' + category + r'\.sh', name)
        if match is None:
            raise ValueError(f'Unexpected proc name in original jobs.txt: {name!r}')
        subject, lock, domain = match.groups()
        subjects.setdefault(subject, set()).add((lock, domain))
        proc = output / name
        custom = output / ('decode_' + name[5:-3] + '.py')
        if not proc.is_file() or not custom.is_file():
            raise FileNotFoundError(f'Missing original proc/custom Python pair: {proc}, {custom}')
        text = proc.read_text(encoding='utf-8-sig')
        if not text.startswith('#!/bin/bash -l\n'):
            raise ValueError(f'Original proc needs a login shell: {proc}')
        header = dict(re.findall(r'^#SBATCH --([a-z-]+)=(\S+)\s*$', text, flags=re.M))
        expected = dict(zip(('cpus-per-task', 'mem-per-cpu', 'time', 'account'), resources))
        expected.update(nodes='1', **{'ntasks-per-node': '1'})
        if any(header.get(key) != value for key, value in expected.items()):
            raise ValueError(f'Original proc resource headers differ from generator configuration: {proc}')
        tasks.append(proc.as_posix())
    if any(value != {('s1', 'dot'), ('s1', 'line'), ('s2', 'dot'), ('s2', 'line')}
           for value in subjects.values()):
        raise ValueError(f'Original jobs.txt must contain all four conditions per subject: {output}')
    print(f'{category}: {len(subjects)} subjects, {len(names)} original proc jobs; reuse={reuse}')
for name, values in (('single_tasks.txt', tasks), ('single_resources.txt', generators[0][3])):
    with (run / name).open('w', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(values) + '\n')
PYTHON
then
    cat "$RUN/prepare.log"
else
    cat "$RUN/prepare.log" >&2
    exit 1
fi
printf '%s\n' \
    "$BASE/3.decoding_discrete/43.0.group_dot_line_within_decoding_cluster.py" > "$RUN/group_tasks.txt"
mapfile -t RESOURCES < "$RUN/single_resources.txt"
N=$(wc -l < "$RUN/single_tasks.txt")
[[ "$N" -gt 0 ]] || { echo 'No single-subject jobs.' >&2; exit 1; }

for stage in single group; do
    {
        printf '#!/bin/bash -l\nset -euo pipefail\n'
        printf 'RUN=%q\nPY=%q\nSTAGE=%q\n' "$RUN" "$PY" "$stage"
        cat <<'TASK'
INDEX=${SLURM_ARRAY_TASK_ID:?Missing SLURM_ARRAY_TASK_ID}
[[ "$INDEX" =~ ^[0-9]+$ ]] || { echo 'Invalid array index.' >&2; exit 2; }
TASK=$(sed -n "$((INDEX + 1))p" "$RUN/${STAGE}_tasks.txt")
[[ -n "$TASK" && -f "$TASK" ]] || { echo 'Missing selected task.' >&2; exit 1; }
MARKER="$RUN/markers/${STAGE}_${INDEX}"
rm -f "$MARKER.done" "$MARKER.failed"
finish() {
    local code=$?
    printf '%s\n' "$code" > "$MARKER.exitcode"
    if [[ "$code" -eq 0 ]]; then
        printf 'DONE %s %s\n' "$STAGE" "$INDEX" | tee "$MARKER.done"
    else
        printf 'FAILED %s %s exit=%s\n' "$STAGE" "$INDEX" "$code" | tee "$MARKER.failed" >&2
    fi
}
trap finish EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
printf 'START %s %s %s\n' "$STAGE" "$INDEX" "$TASK"
if [[ "$STAGE" == single ]]; then
    bash "$TASK"
else
    cd -- "$(dirname -- "$TASK")"
    "$PY" -u "$TASK" --load-data s1 s2 --decode-type w1 --domain dot line
fi
TASK
    } > "$RUN/run_${stage}.sh"
done
check_active
SINGLE=$(sbatch --parsable --job-name=dl-within-single --array="0-$((N - 1))%$PARALLEL" \
    --account="${RESOURCES[3]}" --nodes=1 --ntasks=1 --cpus-per-task="${RESOURCES[0]}" \
    --mem-per-cpu="${RESOURCES[1]}" --time="${RESOURCES[2]}" \
    --output="$RUN/logs/single_%A_%a.out" --error="$RUN/logs/single_%A_%a.err" \
    "$RUN/run_single.sh")
SINGLE=${SINGLE%%;*}
[[ "$SINGLE" =~ ^[0-9]+$ ]] || { echo 'Invalid single-array Slurm job ID.' >&2; exit 1; }
printf 'single=%s\n' "$SINGLE" > "$RUN/job_ids.txt"
printf '%s\n' "$RUN" > "$BASE/latest_dot_line_within_run.txt"
GROUP=$(sbatch --parsable --job-name=dl-within-group --array=0-0 --dependency="afterok:$SINGLE" \
    --account=ChenQi_13 --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=16G \
    --time="${RESOURCES[2]}" --output="$RUN/logs/group_%A_%a.out" \
    --error="$RUN/logs/group_%A_%a.err" "$RUN/run_group.sh")
GROUP=${GROUP%%;*}
[[ "$GROUP" =~ ^[0-9]+$ ]] || { echo 'Invalid group-array Slurm job ID; single job is recorded.' >&2; exit 1; }
printf 'group=%s\n' "$GROUP" >> "$RUN/job_ids.txt"
printf 'Submitted %s discrete single tasks (job %s), then 1 group task afterok (job %s).\nRun: %s\n' "$N" "$SINGLE" "$GROUP" "$RUN"
if QUEUE=$(squeue -a -h -r -u "${USER:-$(id -un)}" -o '%F|%i|%j|%T|%M|%R'); then
    printf '%s\n' "$QUEUE"
else
    echo 'Queue snapshot unavailable; submitted job IDs and logs are recorded.' >&2
fi
