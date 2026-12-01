#!/bin/bash -l
# Prepare each cohort once, fit heldout-person folds, then compute group curves.
set -euo pipefail
REUSE=0
case "${1:-}" in
    '') ;;
    --reuse) REUSE=1 ;;
    --help|-h)
        printf 'Usage: bash submit_dot_line_loso_slurm.sh [--reuse]\n'
        printf 'Optional env: DOT_LINE_LOSO_ROOT, DOT_LINE_LOSO_PYTHON, DOT_LINE_LOSO_PARALLEL (4), DOT_LINE_LOSO_PERMUTATIONS (5000).\n'
        exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { printf 'Only --reuse is accepted.\n' >&2; exit 2; }
ROOT=${DOT_LINE_LOSO_ROOT:-/home/ChenQi_13/xiangmu}
PY=${DOT_LINE_LOSO_PYTHON:-/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python}
PARALLEL=${DOT_LINE_LOSO_PARALLEL:-4}
PERMUTATIONS=${DOT_LINE_LOSO_PERMUTATIONS:-5000}
[[ "$PARALLEL" =~ ^[1-9][0-9]*$ && "$PERMUTATIONS" =~ ^[1-9][0-9]*$ ]] || {
    printf 'Parallel limit and permutation count must be positive integers.\n' >&2; exit 2;
}
BASE="$ROOT/scripts/py"
[[ -d "$BASE" && -x "$PY" ]] || { printf 'Missing project scripts or executable Python.\n' >&2; exit 1; }
printf 'Checking the decoding Python and plotting dependencies.\n'
"$PY" -c 'import sys,numpy,scipy,pandas,sklearn,mne,joblib,matplotlib; matplotlib.use("Agg"); import seaborn; print("Runtime OK: " + sys.executable)'
LOCK="$BASE/.dot_line_loso_submit.lock"
mkdir "$LOCK" 2>/dev/null || { printf 'Another LOSO submission is being prepared.\n' >&2; exit 1; }
trap 'rmdir "$LOCK"' EXIT
check_active() {
    local active
    active=$(squeue -a -h -r -u "${USER:-$(id -un)}" -o '%F|%j' |
        awk -F '|' '$2 ~ /^dl-loso-/')
    [[ -z "$active" ]] || {
        printf 'Finish active LOSO tasks before rebuilding caches or resubmitting:\n%s\n' "$active" >&2
        return 1
    }
}
check_active
WORK=$(mktemp -d "$BASE/dot_line_loso_run_$(date +%Y%m%d_%H%M%S)_XXXXXX")
mkdir -p "$WORK/logs" "$WORK/markers"
printf 'Preparing LOSO task lists: %s\n' "$WORK"
if "$PY" - "$ROOT" "$WORK" "$REUSE" <<'PYTHON' > "$WORK/prepare_submission.log" 2>&1
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

root, work, reuse = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3] == '1'
base = root / 'scripts/py'
tasks = {'prepare': [], 'fold': [], 'group': []}
common_resources = None
for category in ('discrete',):
    path = base / ('3.decoding_' + category) / '44.1.generate_jobs_dot_line_loso.py'
    spec = importlib.util.spec_from_file_location('_loso_submit_' + category, path)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    locks, targets, directions = generator._validate_configuration()
    if (set(locks) != {'s1', 's2'} or tuple(targets) != ('w1',)
            or set(directions) != {'dot_to_line', 'line_to_dot'}
            or generator.CATEGORY != category or Path(generator.PROJECT_ROOT).resolve() != root):
        raise ValueError('The discrete generator must select S1/S2, w1, both directions and this project')
    resources = dict(cpus=generator.n_jobs, mem_gb=generator.mem_gb,
                     wall_time=generator.wall_time, account=generator.account)
    if resources['account'] != 'ChenQi_13' or (common_resources is not None and resources != common_resources):
        raise ValueError('The discrete generator requires account ChenQi_13')
    common_resources = resources
    output = Path(generator.scripts_folder).resolve()
    if not reuse:
        names = generator.discover_subjects(generator.CLEAN_EEG_ROOT, generator.subjects)
        generator.generate_subject_bundle(names)
    if not output.is_dir():
        raise FileNotFoundError('Existing generated directory required by --reuse: ' + str(output))
    manifest = json.loads((output / 'subjects.json').read_text(encoding='utf-8'))
    settings = dict(n_jobs=generator.n_jobs, random_state=generator.random_state,
                    c_value=generator.c_value, max_iter=generator.max_iter)
    if (manifest.get('schema') != 'dot-line-loso-jobs-v1' or manifest.get('category') != category
            or manifest.get('locks') != list(locks) or manifest.get('targets') != list(targets)
            or manifest.get('directions') != list(directions) or manifest.get('settings') != settings
            or manifest.get('resources') != resources):
        raise ValueError('Generated cohort/settings differ from current generator: ' + category)
    names = generator._validate_subjects(manifest['subjects'])
    expected_fold = ['proc_{}_{}_w1_{}_{}.sh'.format(subject, lock, direction, category)
                     for lock in locks for subject in names for direction in directions]
    expected_prepare = ['proc_prepare_{}_w1_{}.sh'.format(lock, category) for lock in locks]
    expected_artifacts = {'common_settings.py', 'utils.py', 'eeg_baseline.py'}
    for stage, filename, expected in [('prepare', 'prepare_jobs.txt', expected_prepare),
                                       ('fold', 'jobs.txt', expected_fold)]:
        actual = (output / filename).read_text(encoding='utf-8-sig').splitlines()
        if actual != expected:
            raise ValueError('Generated job list differs from frozen cohort: ' + str(output / filename))
        for shell in actual:
            python = shell[5:-3] + '.py' if stage == 'prepare' else 'decode_' + shell[5:-3] + '.py'
            expected_artifacts.update((shell, python))
            text = (output / shell).read_text(encoding='utf-8-sig')
            if not text.startswith('#!/bin/bash -l\n'):
                raise ValueError('Generated task must use a login shell')
            tree = ast.parse((output / python).read_text(encoding='utf-8-sig'))
            values = {node.targets[0].id: node.value for node in tree.body
                      if isinstance(node, ast.Assign) and len(node.targets) == 1
                      and isinstance(node.targets[0], ast.Name)}
            frozen_root = values['PROJECT_ROOT']
            if (not isinstance(frozen_root, ast.Call) or not isinstance(frozen_root.func, ast.Name)
                    or frozen_root.func.id != 'Path' or len(frozen_root.args) != 1
                    or Path(ast.literal_eval(frozen_root.args[0])).resolve() != root
                    or ast.literal_eval(values['subjects']) != names
                    or ast.literal_eval(values['CATEGORY']) != category
                    or ast.literal_eval(values['analysis']) != ('prepare' if stage == 'prepare' else 'fold')):
                raise ValueError('Generated Python lost frozen project/cohort/category: ' + python)
            tasks[stage].append((output / shell).as_posix())
    hashes = manifest.get('artifact_sha256', {})
    if set(hashes) != expected_artifacts:
        raise ValueError('Generated artifact hash list is incomplete or unexpected')
    for name, digest in hashes.items():
        if hashlib.sha256((output / name).read_bytes()).hexdigest() != digest:
            raise ValueError('Generated source/dependency changed: ' + str(output / name))
    group = path.with_name('45.0.group_dot_line_loso.py')
    if not group.is_file():
        raise FileNotFoundError(str(group))
    tasks['group'].append(group.as_posix())
    print('{}: {} subjects, {} preparation jobs, {} heldout folds; reuse={}'.format(
        category, len(names), len(expected_prepare), len(expected_fold), reuse))
for stage, values in tasks.items():
    with (work / (stage + '_tasks.txt')).open('w', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(values) + '\n')
with (work / 'resources.txt').open('w', encoding='utf-8', newline='\n') as stream:
    stream.write('\n'.join(str(common_resources[k]) for k in
        ('cpus', 'mem_gb', 'wall_time', 'account')) + '\n')
PYTHON
then
    cat "$WORK/prepare_submission.log"
else
    cat "$WORK/prepare_submission.log" >&2
    exit 1
fi
mapfile -t RESOURCES < "$WORK/resources.txt"
for STAGE in prepare fold group; do
    {
        printf '#!/bin/bash -l\nset -euo pipefail\n'
        printf 'WORK=%q\nPY=%q\nROOT=%q\nSTAGE=%q\nPERMUTATIONS=%q\n' "$WORK" "$PY" "$ROOT" "$STAGE" "$PERMUTATIONS"
        cat <<'TASK'
INDEX=${SLURM_ARRAY_TASK_ID:?Missing SLURM_ARRAY_TASK_ID}
[[ "$INDEX" =~ ^[0-9]+$ ]] || { printf 'Invalid array index.\n' >&2; exit 2; }
TASK=$(sed -n "$((INDEX + 1))p" "$WORK/${STAGE}_tasks.txt")
[[ -n "$TASK" && -f "$TASK" ]] || { printf 'Missing selected task.\n' >&2; exit 1; }
MARKER="$WORK/markers/${STAGE}_${INDEX}"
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
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
printf 'START %s %s %s\n' "$STAGE" "$INDEX" "$TASK"
if [[ "$STAGE" == group ]]; then
    cd -- "$(dirname -- "$TASK")"
    "$PY" -u "$TASK" --project-root "$ROOT" --load-data s1 s2 --decode-type w1 \
        --direction dot_to_line line_to_dot --n-permutations "$PERMUTATIONS"
else
    bash "$TASK"
fi
TASK
    } > "$WORK/run_${STAGE}.sh"
done
check_active
N_PREPARE=$(wc -l < "$WORK/prepare_tasks.txt")
N_FOLD=$(wc -l < "$WORK/fold_tasks.txt")
[[ "$N_PREPARE" -eq 2 && "$N_FOLD" -gt 0 ]] || { printf 'Invalid prepared task counts.\n' >&2; exit 1; }
PREPARE=$(sbatch --parsable --job-name=dl-loso-prepare --array="0-$((N_PREPARE-1))%$PARALLEL" \
    --account="${RESOURCES[3]}" --nodes=1 --ntasks=1 --cpus-per-task=1 --mem="${RESOURCES[1]}G" \
    --time="${RESOURCES[2]}" --output="$WORK/logs/prepare_%A_%a.out" --error="$WORK/logs/prepare_%A_%a.err" "$WORK/run_prepare.sh")
PREPARE=${PREPARE%%;*}
[[ "$PREPARE" =~ ^[0-9]+$ ]] || { printf 'Invalid prepare Job ID.\n' >&2; exit 1; }
printf 'prepare=%s\n' "$PREPARE" > "$WORK/job_ids.txt"
printf '%s\n' "$WORK" > "$BASE/latest_dot_line_loso_run.txt"
FOLD=$(sbatch --parsable --job-name=dl-loso-fold --array="0-$((N_FOLD-1))%$PARALLEL" --dependency="afterok:$PREPARE" \
    --account="${RESOURCES[3]}" --nodes=1 --ntasks=1 --cpus-per-task="${RESOURCES[0]}" --mem="${RESOURCES[1]}G" \
    --time="${RESOURCES[2]}" --output="$WORK/logs/fold_%A_%a.out" --error="$WORK/logs/fold_%A_%a.err" "$WORK/run_fold.sh")
FOLD=${FOLD%%;*}
[[ "$FOLD" =~ ^[0-9]+$ ]] || { printf 'Invalid fold Job ID; preparation is recorded.\n' >&2; exit 1; }
printf 'fold=%s\n' "$FOLD" >> "$WORK/job_ids.txt"
GROUP=$(sbatch --parsable --job-name=dl-loso-group --array=0-0 --dependency="afterok:$FOLD" \
    --account="${RESOURCES[3]}" --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=16G \
    --time="${RESOURCES[2]}" --output="$WORK/logs/group_%A_%a.out" --error="$WORK/logs/group_%A_%a.err" "$WORK/run_group.sh")
GROUP=${GROUP%%;*}
[[ "$GROUP" =~ ^[0-9]+$ ]] || { printf 'Invalid group Job ID; previous jobs are recorded.\n' >&2; exit 1; }
printf 'group=%s\n' "$GROUP" >> "$WORK/job_ids.txt"
printf 'Submitted 2 discrete preparations (%s), %s heldout folds (%s), then 1 group task (%s).\nLogs: %s/logs\n' \
    "$PREPARE" "$N_FOLD" "$FOLD" "$GROUP" "$WORK"
