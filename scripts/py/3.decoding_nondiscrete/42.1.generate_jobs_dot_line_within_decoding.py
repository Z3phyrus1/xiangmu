"""为任务一点/线、任务二点/线各自内部的w1解码生成Python和Slurm shell。"""

import ast
import json
CATEGORY = 'nondiscrete'
import math
from pathlib import Path, PurePosixPath
import re
import shlex
from shutil import copy2


# ===== Analysis selections (each generated Python carries these defaults) =====
subjects = 'auto'
load_data = ('s1', 's2')
decode_type = ('w1',)
domain = ('dot', 'line')
decode_method = 'sliding'
n_jobs = 4
n_splits = 100
test_size = .2  # Held-out test fraction inside the selected dot/line condition.
random_state = 12345
c_value = 1.0
max_iter = 3000

# ===== Server settings =====
conda_setup = '/home/ChenQi_13/miniconda3/etc/profile.d/conda.sh'
conda_env = '/home/ChenQi_13/miniconda3/envs/decoding_env'
node = 1
ntasks_per_node = 1
mem = 5
account = 'ChenQi_13'
wall_time = '100:00:00'
run_tag = 'run1'

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
CLEAN_EEG_ROOT = PROJECT_ROOT / 'data' / 'clean_nondiscrete'
template = SCRIPT_DIR / '42.0.single_subject_dot_line_within_decoding.py'
scripts_folder = SCRIPT_DIR.parent / f'bash_dot_line_within_{run_tag}_nondiscrete'
dependencies = tuple(SCRIPT_DIR / name for name in
                     ('common_settings.py', 'utils.py', 'eeg_baseline.py'))


def _validate_subjects(selection):
    names = [selection] if isinstance(selection, str) else list(selection)
    if not names or any(not isinstance(name, str) or
                        re.fullmatch(r'sub\d+', name) is None for name in names):
        raise ValueError('被试列表必须非空，且每项形如 sub18')
    if len(set(names)) != len(names):
        raise ValueError('被试列表存在重复项')
    return sorted(names, key=lambda name: int(name[3:]))


def discover_subjects(clean_eeg_root, selection='auto'):
    """Exclude empty auto-discovery folders instead of scheduling missing data."""
    root = Path(clean_eeg_root)
    if not root.is_dir():
        raise FileNotFoundError(f'EEG 根目录不存在: {root}')
    if isinstance(selection, str) and selection == 'auto':
        names = []
        for path in root.iterdir():
            if path.is_dir() and re.fullmatch(r'sub\d+', path.name):
                if any(path.glob('clean_epochs_*_ICA_*.fif')):
                    names.append(path.name)
                else:
                    print(f'[SKIP] {path.name}: no clean_epochs_*_ICA_*.fif')
    else:
        names = _validate_subjects(selection)
        missing = [name for name in names if not (root / name).is_dir() or
                   not any((root / name).glob('clean_epochs_*_ICA_*.fif'))]
        if missing:
            raise FileNotFoundError(f'被试缺少 clean EEG 文件: {missing}')
    return _validate_subjects(names)


def _choices(value, name, allowed):
    values = (value,) if isinstance(value, str) else tuple(value)
    if not values or any(item not in allowed for item in values):
        raise ValueError(f'{name} 必须从 {allowed} 中选择')
    if len(set(values)) != len(values):
        raise ValueError(f'{name} 存在重复值')
    return values


def _positive_integer(value, name, *, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} 必须是 >= {minimum} 的整数')


def _validate_configuration():
    locks = _choices(load_data, 'load_data', ('s1', 's2'))
    targets = _choices(decode_type, 'decode_type', ('w1',))
    domains = _choices(domain, 'domain', ('dot', 'line'))
    if decode_method != 'sliding':
        raise ValueError('本分析 decode_method 必须是 sliding')
    for name, value in [('n_jobs', n_jobs), ('n_splits', n_splits),
                        ('max_iter', max_iter), ('node', node),
                        ('ntasks_per_node', ntasks_per_node), ('mem', mem)]:
        _positive_integer(value, name)
    _positive_integer(random_state, 'random_state', minimum=0)
    if random_state >= 2**32:
        raise ValueError('random_state 必须小于 2**32')
    for name, value in [('test_size', test_size), ('c_value', c_value)]:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'{name} 必须是有限数字')
    if not 0 < test_size < 1 or c_value <= 0:
        raise ValueError('需要 0 < test_size < 1 且 c_value > 0')
    for name, value in [('conda_setup', conda_setup), ('conda_env', conda_env)]:
        if not isinstance(value, str) or not PurePosixPath(value).is_absolute() or '\n' in value or '\r' in value:
            raise ValueError(f'{name} 必须是服务器的绝对路径')
    if not isinstance(account, str) or re.fullmatch(r'[A-Za-z0-9_.-]+', account) is None:
        raise ValueError('account 包含无效字符')
    if not isinstance(wall_time, str) or re.fullmatch(r'\d+:([0-5]\d):([0-5]\d)', wall_time) is None:
        raise ValueError('wall_time 必须形如 100:00:00')
    if not isinstance(run_tag, str) or re.fullmatch(r'[A-Za-z0-9_.-]+', run_tag) is None:
        raise ValueError('run_tag 包含无效字符')
    return locks, targets, domains


def _customize(source, replacements):
    """Replace unique literal, one-line, top-level template settings."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    for name, value in replacements.items():
        assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == name
                               for target in node.targets)]
        if (len(assignments) != 1 or len(assignments[0].targets) != 1 or
                assignments[0].lineno != assignments[0].end_lineno):
            raise ValueError(f'模板顶层变量 {name} 必须恰有一个单行赋值')
        rendered = f'Path({str(value)!r})' if name == 'PROJECT_ROOT' else repr(value)
        lines[assignments[0].lineno - 1] = f'{name} = {rendered}\n'
    customized = ''.join(lines)
    compile(customized, '<generated dot-line decoder>', 'exec')
    return customized


def _render_shell(job_key, python_name, bundle_dir):
    # Slurm copies this script into its spool: BASH_SOURCE no longer points at
    # the bundle. Save the generation-time absolute directory for Slurm jobs;
    # direct `bash /path/proc_*.sh` can instead resolve the actual script path.
    folder = shlex.quote(str(bundle_dir.resolve()))
    return f'''#!/bin/bash -l
#SBATCH --job-name=P-{job_key}
#SBATCH --output=outputs/out_{job_key}_%j.txt
#SBATCH --error=outputs/err_{job_key}_%j.txt
#SBATCH --time={wall_time}
#SBATCH --ntasks-per-node={ntasks_per_node}
#SBATCH --cpus-per-task={n_jobs}
#SBATCH --nodes={node}
#SBATCH --account={account}
#SBATCH --mem-per-cpu={mem}G
#SBATCH --chdir={bundle_dir.resolve()}

set -euo pipefail
if [[ -n "${{SLURM_JOB_ID:-}}" ]]; then
    JOB_DIR={folder}
else
    JOB_DIR="$(cd -- "$(dirname -- "${{BASH_SOURCE[0]}}")" && pwd)"
fi
cd -- "$JOB_DIR"
source {shlex.quote(conda_setup)}
conda activate {shlex.quote(conda_env)}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -u {shlex.quote(python_name)}
'''


def _write_lf(path, content):
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(content)


def _batch_shell():
    return '''#!/bin/bash -l
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
mkdir -p ssh_logs
shopt -s nullglob
scripts=(proc_sub*.sh)
if [ "${#scripts[@]}" -eq 0 ]; then
    echo "ERROR: no proc_sub*.sh in $PWD"
    exit 1
fi
failed=0
for script in "${scripts[@]}"; do
    log="ssh_logs/${script%.sh}.log"
    echo "START $script LOG=$log"
    if bash "$script" > "$log" 2>&1; then
        echo "DONE $script"
    else
        echo "FAILED $script LOG=$log"
        failed=$((failed + 1))
    fi
done
echo "BATCH FINISHED total=${#scripts[@]} failed=$failed"
test "$failed" -eq 0
'''


def generate_subject_bundle(subject_list, target_dir=None):
    """Validate and render every artifact before creating the output folder."""
    names = _validate_subjects(subject_list)
    locks, targets, domains = _validate_configuration()
    output = Path(target_dir) if target_dir is not None else Path(scripts_folder)
    if output.exists():
        raise FileExistsError(f'目标目录已存在，拒绝覆盖: {output}')
    missing = [str(path) for path in (template, *dependencies) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'缺少模板或依赖文件: {missing}')
    source = template.read_text(encoding='utf-8-sig')
    category_nodes = [node for node in ast.parse(source).body if isinstance(node, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'CATEGORY' for t in node.targets)]
    if len(category_nodes) != 1 or ast.literal_eval(category_nodes[0].value) != CATEGORY:
        raise ValueError('Template category differs from generator category')
    artifacts = []
    for subject in names:
        for lock in locks:
            for target in targets:
                for task_domain in domains:
                    key = f'{subject}_{lock}_{target}_{task_domain}_nondiscrete'
                    python_name = f'decode_{key}.py'
                    variables = dict(sub=subject, load_data=lock, decode_type=target,
                                     domain=task_domain, decode_method=decode_method,
                                     n_jobs=n_jobs, n_splits=n_splits, test_size=test_size,
                                     random_state=random_state, c_value=c_value,
                                     max_iter=max_iter, PROJECT_ROOT=str(PROJECT_ROOT))
                    artifacts.append((python_name, _customize(source, variables),
                                      f'proc_{key}.sh', _render_shell(key, python_name, output)))
    output.mkdir(parents=True, exist_ok=False)
    (output / 'outputs').mkdir()
    for dependency in dependencies:
        copy2(dependency, output / dependency.name)
    for python_name, python_source, shell_name, shell_source in artifacts:
        _write_lf(output / python_name, python_source)
        _write_lf(output / shell_name, shell_source)
    _write_lf(output / 'run_all_ssh.sh', _batch_shell())
    _write_lf(output / 'subjects.json', json.dumps(names, indent=2) + '\n')
    _write_lf(output / 'jobs.txt', ''.join(artifact[2] + '\n' for artifact in artifacts))
    return output


def main():
    locks, targets, domains = _validate_configuration()
    names = discover_subjects(CLEAN_EEG_ROOT, subjects)
    output = generate_subject_bundle(names)
    print(f'已生成 {len(names) * len(locks) * len(targets) * len(domains)} '
          f'组 Python/shell: {output}')
    print('进入该目录后运行 bash run_all_ssh.sh；修改 run_tag 可生成新目录。')


if __name__ == '__main__':
    main()


