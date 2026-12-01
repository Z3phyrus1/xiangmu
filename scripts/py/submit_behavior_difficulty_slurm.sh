#!/bin/bash -l
# Prepare the discrete 46.1 array, 47.0 group job and w1 audit.
set -euo pipefail
ROOT=${BEHAVIOR_DIFFICULTY_ROOT:-/home/ChenQi_13/xiangmu}
PY=${BEHAVIOR_DIFFICULTY_PYTHON:-/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python}
PARALLEL=${BEHAVIOR_DIFFICULTY_PARALLEL:-4}
BASE="$ROOT/scripts/py"
[[ "$PARALLEL" =~ ^[1-9][0-9]*$ ]] || { echo 'Parallelism must be positive.' >&2; exit 1; }
[[ -x "$PY" && -d "$BASE" ]] || { echo 'Missing Python or scripts/py.' >&2; exit 1; }
command -v sbatch >/dev/null
command -v squeue >/dev/null
LOCK="$BASE/.behavior_difficulty_submit.lock"
mkdir "$LOCK" 2>/dev/null || { echo 'Another preparation is active.' >&2; exit 1; }
trap 'rmdir "$LOCK"' EXIT
ACTIVE=$(squeue -a -h -r -u "${USER:-$(id -un)}" -o '%j' | awk '/^BD-(array|group|audit)-/')
[[ -z "$ACTIVE" ]] || { printf 'These behavior-difficulty jobs are still active:\n%s\n' "$ACTIVE" >&2; exit 1; }
printf 'Checking decoding environment...\n'
"$PY" -c 'import numpy,pandas,scipy,sklearn,mne,matplotlib,seaborn'
RUN=$(mktemp -d "$BASE/behavior_difficulty_run_$(date +%Y%m%d_%H%M%S)_XXXXXX")
mkdir -p "$RUN/logs"
printf '%s\n' "$RUN" > "$BASE/latest_behavior_difficulty_run.txt"
printf 'Run: %s\n' "$RUN"
export BEHAVIOR_DIFFICULTY_PROJECT_ROOT="$ROOT"
printf 'Computing behavior threshold; log: %s/behavior.log\n' "$RUN"
"$PY" "$BASE/4.behavior_analysis/define_behavior_difficulty.py" \
    --results-dir "$RUN/behavior" --figures-dir "$RUN/behavior_figures" \
    > "$RUN/behavior.log" 2>&1 || { cat "$RUN/behavior.log"; exit 1; }
printf 'Generating discrete jobs; log: %s/generation.log\n' "$RUN"
"$PY" - "$ROOT" "$RUN" "$PARALLEL" <<'PYTHON' > "$RUN/generation.log" 2>&1 || { cat "$RUN/generation.log"; exit 1; }
import importlib.util,json,sys
from pathlib import Path
root,run=map(Path,sys.argv[1:3])
records=[]
for category in ('discrete',):
    folder=root/'scripts/py'/('3.decoding_'+category)
    path=folder/'46.1.generate_jobs_behavior_defined_difficulty.py'
    sys.path.insert(0,str(folder))
    try:
        sys.modules.pop('behavior_difficulty',None)
        spec=importlib.util.spec_from_file_location('generate_behavior_'+category,path)
        g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
        jobs=g.generate_jobs('auto',('s1','r1','s2'),('acc1','acc2','w1'),
            run/'behavior/definition.json',4,run.name,int(sys.argv[3]))
        records.append(dict(category=category,job_dir=str(jobs.resolve()),jobs={}))
    finally:
        sys.path.pop(0)
(run/'submission.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')
PYTHON
cat "$RUN/generation.log"
for category in discrete; do
    JOB_DIR=$("$PY" -c 'import json,sys; print(next(r["job_dir"] for r in json.load(open(sys.argv[1])) if r["category"]==sys.argv[2]))' "$RUN/submission.json" "$category")
    # Freeze 47.0 and the audit script alongside the generated sources.
    cp "$BASE/3.decoding_$category/47.0.group_behavior_defined_difficulty_cluster.py" "$JOB_DIR/47.0.group_behavior_defined_difficulty_cluster.py"
    cp "$BASE/check_behavior_difficulty.py" "$JOB_DIR/check_behavior_difficulty.py"
    SINGLE=$(sbatch --parsable "$JOB_DIR/submit_array.sh")
    SINGLE=${SINGLE%%;*}
    [[ "$SINGLE" =~ ^[0-9]+$ ]] || { echo 'Invalid single Job ID.' >&2; exit 1; }
    "$PY" - "$RUN/submission.json" "$category" single "$SINGLE" <<'PYTHON'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);records=json.loads(p.read_text())
next(r for r in records if r['category']==sys.argv[2])['jobs'][sys.argv[3]]=sys.argv[4]
p.write_text(json.dumps(records,indent=2)+'\n')
PYTHON
    GROUP=$(sbatch --parsable --dependency="afterok:$SINGLE" "$JOB_DIR/group.sh")
    GROUP=${GROUP%%;*}
    "$PY" - "$RUN/submission.json" "$category" group "$GROUP" <<'PYTHON'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);records=json.loads(p.read_text())
next(r for r in records if r['category']==sys.argv[2])['jobs'][sys.argv[3]]=sys.argv[4]
p.write_text(json.dumps(records,indent=2)+'\n')
PYTHON
    cat > "$RUN/audit_$category.sh" <<AUDIT
#!/bin/bash -l
#SBATCH --job-name=BD-audit-$category
#SBATCH --account=ChenQi_13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=$RUN/logs/audit_${category}_%j.out
#SBATCH --error=$RUN/logs/audit_${category}_%j.err
set -euo pipefail
"$PY" -u "$JOB_DIR/check_behavior_difficulty.py" --root "$ROOT" --job-dir "$JOB_DIR"
AUDIT
    AUDIT_ID=$(sbatch --parsable --dependency="afterany:$SINGLE" "$RUN/audit_$category.sh")
    AUDIT_ID=${AUDIT_ID%%;*}
    "$PY" - "$RUN/submission.json" "$category" audit "$AUDIT_ID" <<'PYTHON'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);records=json.loads(p.read_text())
next(r for r in records if r['category']==sys.argv[2])['jobs'][sys.argv[3]]=sys.argv[4]
p.write_text(json.dumps(records,indent=2)+'\n')
PYTHON
    printf '%s: single=%s group=%s audit=%s\n' "$category" "$SINGLE" "$GROUP" "$AUDIT_ID"
done
printf 'Submitted discrete: S1/R1/S2 x acc1/acc2/w1.\nRun: %s\n' "$RUN"
printf 'Group starts after successful subject jobs; w1 audit runs after any subject-job outcome.\n'
