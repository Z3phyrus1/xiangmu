"""Generate standalone cohort-preparation and heldout-person LOSO jobs."""
import ast
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shlex

CATEGORY = 'nondiscrete'
subjects = 'auto'
load_data = ('s1', 's2')
decode_type = ('w1',)
direction = ('dot_to_line', 'line_to_dot')
n_jobs = 4
random_state = 12345
c_value = 1.0
max_iter = 3000
run_tag = 'run1'
mem_gb = 32
wall_time = '100:00:00'
account = 'ChenQi_13'
conda_setup = '/home/ChenQi_13/miniconda3/etc/profile.d/conda.sh'
conda_env = '/home/ChenQi_13/miniconda3/envs/decoding_env'

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
CLEAN_EEG_ROOT = PROJECT_ROOT / 'data' / ('clean_' + CATEGORY)
template = SCRIPT_DIR / '44.0.cross_subject_dot_line_loso.py'
scripts_folder = SCRIPT_DIR.parent / ('bash_dot_line_loso_' + run_tag + '_' + CATEGORY)
dependencies = tuple(SCRIPT_DIR / name for name in ('common_settings.py', 'utils.py', 'eeg_baseline.py'))


def _validate_subjects(selection):
    names = [selection] if isinstance(selection, str) else list(selection)
    if (len(names) < 2 or len(set(names)) != len(names)
            or any(not isinstance(name, str) or re.fullmatch(r'sub\d+', name) is None for name in names)):
        raise ValueError('LOSO requires at least two unique subN subjects')
    return sorted(names, key=lambda name: int(name[3:]))


def discover_subjects(clean_eeg_root, selection='auto'):
    """Reuse the existing generators' clean-epoch discovery and numeric order."""
    root = Path(clean_eeg_root)
    if not root.is_dir():
        raise FileNotFoundError('Missing clean EEG directory: ' + str(root))
    if isinstance(selection, str) and selection == 'auto':
        names = [p.name for p in root.iterdir() if p.is_dir() and re.fullmatch(r'sub\d+', p.name)
                 and any(p.glob('clean_epochs_*_ICA_*.fif'))]
    else:
        names = _validate_subjects(selection)
        missing = [name for name in names if not (root / name).is_dir()
                   or not any((root / name).glob('clean_epochs_*_ICA_*.fif'))]
        if missing:
            raise FileNotFoundError('Subjects missing clean EEG files: ' + str(missing))
    return _validate_subjects(names)


def _choices(value, name, allowed):
    values = (value,) if isinstance(value, str) else tuple(value)
    if not values or len(set(values)) != len(values) or any(item not in allowed for item in values):
        raise ValueError('{} must select unique values from {}'.format(name, allowed))
    return values


def _validate_configuration():
    locks = _choices(load_data, 'load_data', ('s1', 's2'))
    targets = _choices(decode_type, 'decode_type', ('w1',))
    directions = _choices(direction, 'direction', ('dot_to_line', 'line_to_dot'))
    for name, value in [('n_jobs', n_jobs), ('max_iter', max_iter), ('mem_gb', mem_gb)]:
        if type(value) is not int or value < 1:
            raise ValueError(name + ' must be a positive integer')
    if type(random_state) is not int or not 0 <= random_state < 2**32:
        raise ValueError('random_state must be an integer seed below 2**32')
    if isinstance(c_value, bool) or not isinstance(c_value, (int, float)) or not math.isfinite(c_value) or c_value <= 0:
        raise ValueError('c_value must be positive and finite')
    for name, value in [('conda_setup', conda_setup), ('conda_env', conda_env)]:
        if (not isinstance(value, str) or not PurePosixPath(value).is_absolute()
                or any(c in value for c in '\n\r\0')):
            raise ValueError(name + ' must be an absolute server path')
    for name, value in [('account', account), ('run_tag', run_tag)]:
        if not isinstance(value, str) or re.fullmatch(r'[A-Za-z0-9_.-]+', value) is None:
            raise ValueError('Invalid ' + name)
    if not isinstance(wall_time, str) or re.fullmatch(r'\d+:[0-5]\d:[0-5]\d', wall_time) is None:
        raise ValueError('wall_time must have the form 100:00:00')
    return locks, targets, directions


def _customize(source, replacements):
    """Reuse audited unique one-line top-level assignment customization."""
    tree, lines = ast.parse(source), source.splitlines(keepends=True)
    for name, value in replacements.items():
        nodes = [node for node in tree.body if isinstance(node, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)]
        if len(nodes) != 1 or len(nodes[0].targets) != 1 or nodes[0].lineno != nodes[0].end_lineno:
            raise ValueError('Template needs exactly one single-line setting: ' + name)
        rendered = 'Path({!r})'.format(str(value)) if name == 'PROJECT_ROOT' else repr(value)
        lines[nodes[0].lineno - 1] = '{} = {}\n'.format(name, rendered)
    customized = ''.join(lines)
    compile(customized, '<generated LOSO decoder>', 'exec')
    return customized


def _render_shell(key, python_name, output, cpus):
    folder = shlex.quote(str(output))
    return '''#!/bin/bash -l
#SBATCH --job-name=dl-loso-{key}
#SBATCH --output=outputs/out_{key}_%j.txt
#SBATCH --error=outputs/err_{key}_%j.txt
#SBATCH --time={wall}
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --nodes=1
#SBATCH --account={account}
#SBATCH --mem={memory}G
#SBATCH --chdir={folder}

set -eo pipefail
if [[ -n "${{SLURM_JOB_ID:-}}" ]]; then
    JOB_DIR={folder}
else
    JOB_DIR="$(cd -- "$(dirname -- "${{BASH_SOURCE[0]}}")" && pwd)"
fi
cd -- "$JOB_DIR"
source {setup}
conda activate {environment}
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -u {python}
'''.format(key=key, wall=wall_time, cpus=cpus, account=account, memory=mem_gb,
           folder=folder, setup=shlex.quote(conda_setup), environment=shlex.quote(conda_env),
           python=shlex.quote(python_name))


def generate_subject_bundle(subject_list, target_dir=None):
    """Render and validate all Python/dependencies before creating any output."""
    names = _validate_subjects(subject_list)
    locks, targets, directions = _validate_configuration()
    output = (Path(target_dir) if target_dir is not None else Path(scripts_folder)).resolve()
    if output.exists():
        raise FileExistsError('Refusing to overwrite an existing bundle: ' + str(output))
    project = Path(PROJECT_ROOT).resolve()
    if any(c in str(output) + str(project) for c in '\n\r\0'):
        raise ValueError('Paths must not contain line breaks or NUL')
    source = Path(template).read_text(encoding='utf-8-sig')
    category_nodes = [n for n in ast.parse(source).body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'CATEGORY' for t in n.targets)]
    if len(category_nodes) != 1 or ast.literal_eval(category_nodes[0].value) != CATEGORY:
        raise ValueError('Template category differs from generator')
    artifacts, jobs, prepares = {}, [], []
    for dependency in dependencies:
        payload = Path(dependency).read_bytes()
        compile(payload.decode('utf-8-sig'), str(dependency), 'exec')
        artifacts[Path(dependency).name] = payload
    for lock in locks:
        cohort = project / 'results' / ('decoding_dot_line_loso_inputs_' + CATEGORY) / (lock + '_w1') / 'cohort.json'
        base = dict(sub=names[0], subjects=names, load_data=lock, decode_type='w1',
                    direction=directions[0], analysis='prepare', n_jobs=1, random_state=random_state,
                    c_value=c_value, max_iter=max_iter, cohort_file=str(cohort), PROJECT_ROOT=str(project))
        key = 'prepare_{}_w1_{}'.format(lock, CATEGORY)
        artifacts[key + '.py'] = _customize(source, base).encode('utf-8')
        shell = 'proc_' + key + '.sh'
        artifacts[shell] = _render_shell(key, key + '.py', output, 1).encode('utf-8')
        prepares.append(shell)
        for subject in names:
            for transfer in directions:
                key = '{}_{}_w1_{}_{}'.format(subject, lock, transfer, CATEGORY)
                variables = dict(base, sub=subject, direction=transfer, analysis='fold', n_jobs=n_jobs)
                python_name, shell = 'decode_' + key + '.py', 'proc_' + key + '.sh'
                artifacts[python_name] = _customize(source, variables).encode('utf-8')
                artifacts[shell] = _render_shell(key, python_name, output, n_jobs).encode('utf-8')
                jobs.append(shell)
    manifest = dict(schema='dot-line-loso-jobs-v1', category=CATEGORY, subjects=names,
        locks=list(locks), targets=list(targets), directions=list(directions),
        settings=dict(n_jobs=n_jobs, random_state=random_state, c_value=c_value, max_iter=max_iter),
        resources=dict(cpus=n_jobs, mem_gb=mem_gb, wall_time=wall_time, account=account),
        artifact_sha256={name: hashlib.sha256(payload).hexdigest() for name, payload in artifacts.items()})
    artifacts['subjects.json'] = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode('utf-8')
    artifacts['jobs.txt'] = ''.join(name + '\n' for name in jobs).encode('utf-8')
    artifacts['prepare_jobs.txt'] = ''.join(name + '\n' for name in prepares).encode('utf-8')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'outputs').mkdir()
    for name, payload in artifacts.items():
        (output / name).write_bytes(payload)
    return output


def main():
    names = discover_subjects(CLEAN_EEG_ROOT, subjects)
    output = generate_subject_bundle(names)
    print('[GENERATED] {} subjects: {}'.format(len(names), output))
    print('Prepare jobs are in prepare_jobs.txt; heldout folds are in jobs.txt.')


if __name__ == '__main__':
    main()
