"""每个被试生成一份预处理 Python 和一份 Slurm shell；不自动提交。

服务器运行本文件前可修改下面的 subjects、环境路径和资源设置。
输出到 scripts/py/1.preprocessing/bash_preprocessing_aftersoto_run1；已有目录拒绝覆盖。
注意：实际预处理仍按 2.0 原有行为覆盖对应 clean FIF，勿重复提交同一被试。
"""

import re
from pathlib import Path
from shutil import copy2


# ===== 被试选择：自动扫描 data/eeg 下含 */*.vhdr 的 sub* 目录 =====
subjects = "auto"  # 或 "sub18"、["sub18", "sub25"]

# ===== 服务器设置 =====
conda_setup = "/home/ChenQi_13/miniconda3/etc/profile.d/conda.sh"
conda_env = "/home/ChenQi_13/miniconda3/envs/decoding_env"
n_jobs = 4  # 每个被试任务申请的 CPU 数；各 session 仍顺序处理
mem = 5  # 每 CPU 内存，单位 GB；默认总计 20 GB
account = "ChenQi_13"
wall_time = "100:00:00"
run_tag = "run1"  # 再次生成时改成 run2 等，不覆盖旧任务目录

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
RAW_EEG_ROOT = PROJECT_ROOT / "data" / "eeg"
template = SCRIPT_DIR / "2.0.preprocessing_aftersoto.py"
scripts_folder = SCRIPT_DIR / f"bash_preprocessing_aftersoto_{run_tag}"
dependencies = tuple(SCRIPT_DIR / name for name in (
    "common_settings.py", "utils.py", "eeg_baseline.py",
))


def _validate_subjects(selection):
    names = [selection] if isinstance(selection, str) else list(selection)
    if not names or any(not isinstance(name, str) or
                        re.fullmatch(r"sub\d+", name) is None for name in names):
        raise ValueError("被试列表不能为空，名称必须形如 sub18")
    if len(set(names)) != len(names):
        raise ValueError("被试列表中有重复项")
    return sorted(names, key=lambda name: (int(name[3:]), name))


def discover_subjects(raw_eeg_root, selection):
    root = Path(raw_eeg_root)
    if not root.is_dir():
        raise FileNotFoundError(f"原始 EEG 目录不存在: {root}")
    if selection == "auto":
        selection = [path.name for path in root.iterdir()
                     if path.is_dir() and re.fullmatch(r"sub\d+", path.name)
                     and any(file.is_file() for file in path.glob("*/*.vhdr"))]
    names = _validate_subjects(selection)
    missing = [name for name in names
               if not any(file.is_file() for file in (root / name).glob("*/*.vhdr"))]
    if missing:
        raise FileNotFoundError(f"以下被试缺少 */*.vhdr 原始文件: {missing}")
    return names


def _render_python(source, subject):
    source, count = re.subn(r"^subject\s*=.*$", f"subject = {subject!r}",
                            source, flags=re.MULTILINE)
    if count != 1:
        raise ValueError(f"模板必须恰好有一个顶部 subject 赋值，实际为 {count}")
    # 原脚本第二次 insert(0) 会让父目录遮蔽随任务复制的预处理依赖。
    # 仅调整生成副本，2.0 和 process_recording 均保持原样。
    source = source.replace("sys.path.insert(0, str(HERE.parent))",
                            "sys.path.append(str(HERE.parent))")
    # 新目录多一层：从生成文件自身定位项目根，不再依赖运行时 cwd。
    source, count = re.subn(r"os\.path\.join\('\.\./\.\./\.\.',",
                            "os.path.join(str(HERE.parents[3]),", source)
    if count != 3:
        raise ValueError(f"模板中应有 3 个主入口项目路径，实际为 {count}；请核对新模板")
    compile(source, str(template), "exec")
    return source


def _render_shell(subject):
    return f"""#!/bin/bash -l
#SBATCH --job-name=Pre-{subject}
#SBATCH --output=outputs/out_{subject}_%j.txt
#SBATCH --error=outputs/err_{subject}_%j.txt
#SBATCH --time={wall_time}
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task={n_jobs}
#SBATCH --nodes=1
#SBATCH --account={account}
#SBATCH --mem-per-cpu={mem}G

set -euo pipefail

source {conda_setup}
conda activate {conda_env}
cd "$SLURM_SUBMIT_DIR"
# 约束 joblib 的 -1 并行和底层数学库线程，不改预处理参数。
export LOKY_MAX_CPU_COUNT="${{SLURM_CPUS_PER_TASK:-{n_jobs}}}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
python3 -u preprocess_{subject}.py
"""


def generate_subject_bundle(subject_list, target_dir=None):
    """先校验全部内容，再生成文件；此函数不读取 EEG 数据、不提交作业。"""
    names = _validate_subjects(subject_list)
    if not isinstance(n_jobs, int) or isinstance(n_jobs, bool) or n_jobs < 1:
        raise ValueError("n_jobs 必须是正整数")
    target = scripts_folder if target_dir is None else Path(target_dir)
    if target.exists():
        raise FileExistsError(f"目标目录已存在，请修改 run_tag: {target}")
    missing = [str(path) for path in (template, *dependencies) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少模板或预处理依赖: {missing}")
    source = template.read_text(encoding="utf-8-sig")
    artifacts = []
    for subject in names:
        artifacts.append((f"preprocess_{subject}.py", _render_python(source, subject)))
        artifacts.append((f"proc_{subject}.sh", _render_shell(subject)))
    for path in dependencies:
        compile(path.read_text(encoding="utf-8-sig"), str(path), "exec")
    target.mkdir(parents=True, exist_ok=False)
    (target / "outputs").mkdir()
    for path in dependencies:
        copy2(path, target / path.name)
    for name, content in artifacts:
        with (target / name).open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
    return target


def main():
    names = discover_subjects(RAW_EEG_ROOT, subjects)
    target = generate_subject_bundle(names)
    print(f"已生成 {len(names)} 组 Python/shell: {target}")
    print(f"日志目录: {target / 'outputs'}")
    print("未提交作业。预处理会覆盖对应 clean FIF，请勿重复提交同一被试。")


if __name__ == "__main__":
    main()
