"""Shared job helpers: current cross-lock jobs and retained historical generators."""
from pathlib import Path
import re
from shutil import copy2

from temporal_inputs import condition_catalog
from analysis_layout import PROFILES, SOURCE_FILES

run_tag = "layout1"
n_jobs = 1
server_python = "/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python"

SCRIPT_DIR = Path(__file__).resolve().parent


def dependencies_for(script_dir):
    names = ("analysis_layout.py", "common_settings.py", "utils.py", "eeg_baseline.py", "generalization.py",
             "temporal_inputs.py", "temporal_generalization.py", "temporal_cli.py")
    return tuple(Path(script_dir) / name for name in names + tuple(SOURCE_FILES.values()))


def _subjects(values):
    if isinstance(values, str):
        values = [values]
    values = list(values)
    if (not values or len(set(values)) != len(values)
            or any(re.fullmatch(r"sub\d+", str(value)) is None for value in values)):
        raise ValueError("Select distinct subject names such as sub79")
    return sorted(values, key=lambda value: int(value[3:]))


def discover_subjects(clean_eeg_root, selection):
    root = Path(clean_eeg_root)
    if not root.is_dir():
        raise FileNotFoundError("Missing EEG root: %s" % root)
    values = ([path.name for path in root.iterdir()
               if path.is_dir() and re.fullmatch(r"sub\d+", path.name)]
              if selection == "auto" else selection)
    chosen = _subjects(values)
    missing = [subject for subject in chosen if not (root / subject).is_dir()]
    if missing:
        raise FileNotFoundError("Missing subject directories: %s" % missing)
    return chosen


def _replace_assignment(source, name, value):
    pattern = re.compile(r"^" + re.escape(name) + r"\s*=.*$", re.MULTILINE)
    if len(pattern.findall(source)) != 1:
        raise ValueError("Template needs exactly one assignment to %s" % name)
    return pattern.sub(lambda match: name + " = " + repr(value), source, count=1)


def _shell(python_name):
    return """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"%s" -u "%s"
""" % (server_python, python_name)


def _batch_shell():
    return """#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
shopt -s nullglob
files=(decode_*.py)
if [ "${#files[@]}" -eq 0 ]; then
    echo "ERROR: No decode_*.py files found"
    exit 1
fi
failed=0
for f in "${files[@]}"; do
    echo "[$(date '+%%F %%T')] START $f"
    if "%s" -u "$f"; then
        echo "DONE $f"
    else
        echo "FAILED $f"
        failed=$((failed + 1))
    fi
done
echo "FINISHED total=${#files[@]} failed=$failed"
test "$failed" -eq 0
""" % server_python


def _write(path, content):
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def generate_subject_bundle(subject_list, target_dir=None, family_selection=None, *,
                            profile=None, script_dir=None, jobs=None, tag=None):
    if profile not in PROFILES:
        raise ValueError("Use a numbered function-specific generalization generator")
    subject_list = _subjects(subject_list)
    folder = Path(script_dir or SCRIPT_DIR)
    allowed = tuple(PROFILES[profile]["families"])
    chosen = list(allowed if family_selection is None else family_selection)
    if not set(chosen).issubset(allowed):
        raise ValueError("This generator only supports %s" % (allowed,))
    specs = condition_catalog(chosen)
    if not specs:
        raise ValueError("Choose at least one analysis family")
    job_count = n_jobs if jobs is None else jobs
    if not isinstance(job_count, int) or isinstance(job_count, bool) or job_count < 1:
        raise ValueError("n_jobs must be a positive integer")
    template_file = folder / PROFILES[profile]["generalization_subject"]
    local_dependencies = dependencies_for(folder)
    output = folder.parent / ("bash_cross_task_generalization_%s_%s_nondiscrete" % (profile, tag or run_tag))
    target = output if target_dir is None else Path(target_dir)
    if target.exists():
        raise FileExistsError("Existing generated directory will not be overwritten: %s" % target)
    missing = [str(path) for path in (template_file, *local_dependencies) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing generated-job dependencies: %s" % missing)
    source = template_file.read_text(encoding="utf-8-sig")
    artifacts = []
    for subject in subject_list:
        for family in chosen:
            key = "%s_%s_nondiscrete" % (subject, family)
            content = source
            for name, value in (("sub", subject), ("families", [family]), ("n_jobs", job_count)):
                content = _replace_assignment(content, name, value)
            compile(content, str(template_file), "exec")
            python_name = "decode_" + key + ".py"
            artifacts.append((python_name, content))
            artifacts.append(("proc_" + key + ".sh", _shell(python_name)))
    batch_source = _batch_shell()
    target.mkdir(parents=True, exist_ok=False)
    (target / "ssh_logs").mkdir()
    for path in local_dependencies:
        copy2(path, target / path.name)
    for name, content in artifacts:
        _write(target / name, content)
    _write(target / "run_all_ssh.sh", batch_source)
    return target


def cross_dependencies_for(script_dir):
    """Dependencies for current cross-lock jobs, including this existing helper."""
    folder=Path(script_dir)
    legacy=dependencies_for(folder)
    extra=('temporal_jobs.py','cross_generalization_inputs.py','cross_generalization.py')
    return tuple(dict.fromkeys(legacy+tuple(folder/name for name in extra)))


def generate_cross_subject_bundle(subject_list,target_dir=None,family_selection=None,*,
                            profile=None,script_dir=None,jobs=1,tag=None):
    from analysis_layout import CROSS_GENERALIZATION_FAMILIES
    import cross_generalization_inputs as inputs
    category = 'nondiscrete'

    if profile not in CROSS_GENERALIZATION_FAMILIES:
        raise ValueError('Use a numbered functional cross-lock generator')
    chosen=list(CROSS_GENERALIZATION_FAMILIES[profile] if family_selection is None else family_selection)
    if not chosen or not set(chosen).issubset(CROSS_GENERALIZATION_FAMILIES[profile]):
        raise ValueError('This cross-lock generator only supports %s' % (CROSS_GENERALIZATION_FAMILIES[profile],))
    inputs.condition_catalog(chosen)
    subjects=_subjects(subject_list)
    if not isinstance(jobs,int) or isinstance(jobs,bool) or jobs < 1:
        raise ValueError('n_jobs must be a positive integer')
    folder=Path(script_dir or SCRIPT_DIR)
    template=folder/PROFILES[profile]['generalization_subject']
    dependencies=cross_dependencies_for(folder)
    target=(folder.parent/('bash_cross_task_generalization_%s_%s_%s' %
                          (profile,tag or "crosslocks1",category)) if target_dir is None else Path(target_dir))
    if target.exists():
        raise FileExistsError('Existing generated directory will not be overwritten: '+str(target))
    missing=[str(path) for path in (template,)+dependencies if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing cross-lock job dependencies: '+', '.join(missing))
    original=template.read_text(encoding='utf-8-sig')
    artifacts=[]
    for subject in subjects:
        for family in chosen:
            content=original
            for name,value in (('sub',subject),('families',[family]),('n_jobs',jobs)):
                content=_replace_assignment(content,name,value)
            compile(content,str(template),'exec')
            key='%s_%s_%s' % (subject,family,category)
            python_name='decode_'+key+'.py'
            artifacts.extend(((python_name,content),('proc_'+key+'.sh',_shell(python_name))))
    target.mkdir(parents=True,exist_ok=False)
    (target/'ssh_logs').mkdir()
    for dependency in dependencies:
        copy2(dependency,target/dependency.name)
    for name,content in artifacts:
        _write(target/name,content)
    _write(target/'run_all_ssh.sh',_batch_shell())
    return target
