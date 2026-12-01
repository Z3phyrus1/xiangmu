"""为每个被试、锁时和目标组合生成定制 Python 与对应 SLURM shell。"""

import re
from pathlib import Path
from shutil import copy2


# ===== Batch selection =====
subjects = "auto"
load_data = ("s1", "r1", "s2")
decode_type = ("acc1", "acc2", "w1")
decode_method = "sliding"


# ===== Server settings =====
conda_setup = "/home/ChenQi_13/miniconda3/etc/profile.d/conda.sh"
conda_env = "/home/ChenQi_13/miniconda3/envs/decoding_env"
n_jobs = 4
node = 1
ntasks_per_node = 1
mem = 5
account = "ChenQi_13"
wall_time = "100:00:00"
run_tag = "layout1"


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
CLEAN_EEG_ROOT = PROJECT_ROOT / "data" / "clean_nondiscrete"

template = SCRIPT_DIR / "19.0.single_subject_sliding_gateabs2.py"
scripts_folder = SCRIPT_DIR.parent / f"bash_sliding_gateabs2_{run_tag}_nondiscrete"
dependencies = (SCRIPT_DIR / "common_settings.py", SCRIPT_DIR / "utils.py", SCRIPT_DIR / "eeg_baseline.py")


def discover_subjects(clean_eeg_root, selection):
    """Resolve ``auto`` or an explicit subject selection from clean_nondiscrete."""
    root = Path(clean_eeg_root)
    if not root.is_dir():
        raise FileNotFoundError(f"EEG 根目录不存在: {root}")
    if selection == "auto":
        names = [
            path.name
            for path in root.iterdir()
            if path.is_dir() and re.fullmatch(r"sub\d+", path.name)
        ]
    elif isinstance(selection, str):
        names = [selection]
    else:
        names = list(selection)
    names = _validate_subject_list(names)
    missing = [name for name in names if not (root / name).is_dir()]
    if missing:
        raise FileNotFoundError(f"缺少被试目录: {missing}")
    return sorted(names, key=lambda name: int(name[3:]))


def _replace_top_level_assignment(source, name, value):
    """Replace exactly one unindented assignment in the Python template."""
    pattern = re.compile(rf"^{re.escape(name)}\s*=.*$", flags=re.MULTILINE)
    updated, count = pattern.subn(f"{name} = {value!r}", source)
    if count != 1:
        raise ValueError(f"模板中的顶部变量 {name!r} 应恰好出现一次，实际为 {count} 次")
    return updated


def _validate_subject_list(subject_list):
    if isinstance(subject_list, str):
        names = [subject_list]
    else:
        names = list(subject_list)
    if not names:
        raise ValueError("没有可生成的被试")
    invalid = [name for name in names if re.fullmatch(r"sub\d+", name) is None]
    if invalid:
        raise ValueError(f"被试名必须形如 sub18: {invalid}")
    if len(set(names)) != len(names):
        raise ValueError("被试列表中存在重复项")
    return names


def _normalize_choices(value, name, allowed):
    values = (value,) if isinstance(value, str) else tuple(value)
    if not values:
        raise ValueError(f"{name} 至少需要一个值")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} 中存在重复值: {values}")
    unsupported = [item for item in values if item not in allowed]
    if unsupported:
        raise ValueError(f"{name} 包含暂不支持的值: {unsupported}")
    return values


def _render_job_script(template_source, subject, lock, target):
    customized = _replace_top_level_assignment(template_source, "sub", subject)
    customized = _replace_top_level_assignment(customized, "load_data", lock)
    customized = _replace_top_level_assignment(customized, "decode_type", target)
    customized = _replace_top_level_assignment(
        customized, "decode_method", decode_method
    )
    return _replace_top_level_assignment(customized, "n_jobs", n_jobs)


def _render_shell(job_key, python_name):
    return f"""#!/bin/bash -l
#SBATCH --job-name=P-{job_key}
#SBATCH --output=outputs/out_{job_key}_%j.txt
#SBATCH --error=outputs/err_{job_key}_%j.txt
#SBATCH --time={wall_time}
#SBATCH --ntasks-per-node={ntasks_per_node}
#SBATCH --cpus-per-task={n_jobs}
#SBATCH --nodes={node}
#SBATCH --account={account}
#SBATCH --mem-per-cpu={mem}G

set -euo pipefail

source {conda_setup}
conda activate {conda_env}
cd "$SLURM_SUBMIT_DIR"
python3 {python_name}
"""


def _write_text_lf(path, content):
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def generate_subject_bundle(subject_list, target_dir=None):
    """Generate one Python/shell pair for every subject, lock, and target."""
    names = _validate_subject_list(subject_list)
    if not isinstance(n_jobs, int) or isinstance(n_jobs, bool) or n_jobs < 1:
        raise ValueError(f"n_jobs 必须是正整数，当前为 {n_jobs!r}")
    locks = _normalize_choices(load_data, "load_data", ("s1", "r1", "s2"))
    targets = _normalize_choices(
        decode_type, "decode_type", ("acc1", "acc2", "w1")
    )
    target = scripts_folder if target_dir is None else Path(target_dir)
    if target.exists():
        raise FileExistsError(f"目标目录已存在，拒绝覆盖: {target}")

    required = (template, *dependencies)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少生成任务所需文件: {missing}")

    template_source = template.read_text(encoding="utf-8-sig")
    artifacts = []
    for subject in names:
        for lock in locks:
            for target_name in targets:
                job_key = f"{subject}_{lock}_{target_name}_nondiscrete"
                python_name = f"decode_{job_key}.py"
                shell_name = f"proc_{job_key}.sh"
                artifacts.append(
                    (
                        python_name,
                        _render_job_script(
                            template_source, subject, lock, target_name
                        ),
                        shell_name,
                        _render_shell(job_key, python_name),
                    )
                )

    target.mkdir(parents=True, exist_ok=False)
    (target / "outputs").mkdir()
    for dependency in dependencies:
        copy2(dependency, target / dependency.name)
    for python_name, python_source, shell_name, shell_source in artifacts:
        _write_text_lf(target / python_name, python_source)
        _write_text_lf(target / shell_name, shell_source)
    return target


def main():
    subject_list = discover_subjects(CLEAN_EEG_ROOT, subjects)
    output_dir = generate_subject_bundle(subject_list)
    locks = _normalize_choices(load_data, "load_data", ("s1", "r1", "s2"))
    targets = _normalize_choices(
        decode_type, "decode_type", ("acc1", "acc2", "w1")
    )
    job_count = len(subject_list) * len(locks) * len(targets)
    print(f"已生成 {job_count} 组 Python/shell: {output_dir}")


if __name__ == "__main__":
    main()
