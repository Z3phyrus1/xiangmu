"""Generate one standalone discrete R1-dot/S2-line Python + Slurm pair per subject.

Each Python runs and saves both transfer directions separately. The
decoder intersects paired trial keys, then uses stratified 80/20 key partitions
so training and test never contain the same behavioral trial across EEG locks.
Each customized decoder keeps full R1 [-500,300) ms and S2 [-420,300) ms;
physical-time overlap is neither excluded nor masked.
"""
import argparse
import ast
import json
import math
from pathlib import Path, PurePosixPath
import re
import shlex


CATEGORY = 'discrete'
subjects = 'auto'
n_jobs = 4
n_splits = 100
test_size = .2
random_state = 12345
c_value = 1.0
max_iter = 3000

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
CLEAN_EEG_ROOT = PROJECT_ROOT / 'data' / 'clean_discrete'
template = SCRIPT_DIR / '48.0.single_subject_r1_s2_dot_line.py'
scripts_folder = SCRIPT_DIR.parent / f'bash_r1_s2_dot_line_{run_tag}_discrete'
dependencies = tuple(SCRIPT_DIR / name for name in (
    '38.0.single_subject_dot_line_cross_decoding.py',
    'common_settings.py', 'utils.py', 'eeg_baseline.py'))
EPOCH_PATTERNS = ('clean_epochs_response1_ICA_*.fif', 'clean_epochs_task2_ICA_*.fif')


def _validate_subjects(selection):
    names = [selection] if isinstance(selection, str) else list(selection)
    if not names or any(not isinstance(name, str) or
                        re.fullmatch(r'sub\d+', name) is None for name in names):
        raise ValueError('Subjects must be a nonempty list such as sub18 sub19')
    if len(set(names)) != len(names):
        raise ValueError('Duplicate subjects are not allowed')
    return sorted(names, key=lambda name: int(name[3:]))


def _has_both_locks(folder):
    return all(any(path.is_file() for path in folder.glob(pattern))
               for pattern in EPOCH_PATTERNS)


def discover_subjects(clean_eeg_root, selection='auto'):
    """Require actual response1 and task2 ICA FIFs, skipping incomplete auto folders."""
    root = Path(clean_eeg_root)
    if not root.is_dir():
        raise FileNotFoundError(f'Clean discrete EEG directory does not exist: {root}')
    if selection == 'auto':
        names = []
        for folder in sorted(root.iterdir()):
            if folder.is_dir() and re.fullmatch(r'sub\d+', folder.name):
                if _has_both_locks(folder):
                    names.append(folder.name)
                else:
                    print(f'[SKIP] {folder.name}: requires response1 and task2 ICA FIFs')
    else:
        names = _validate_subjects(selection)
        missing = [name for name in names if not _has_both_locks(root / name)]
        if missing:
            raise FileNotFoundError(f'Subjects missing response1/task2 ICA FIFs: {missing}')
    return _validate_subjects(names)


def _validate_configuration():
    for name, value in [('n_jobs', n_jobs), ('n_splits', n_splits),
                        ('max_iter', max_iter), ('node', node),
                        ('ntasks_per_node', ntasks_per_node), ('mem', mem)]:
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    if type(random_state) is not int or not 0 <= random_state < 2**32:
        raise ValueError('random_state must be an integer in [0, 2**32)')
    for name, value in [('test_size', test_size), ('c_value', c_value)]:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'{name} must be a finite number')
    if not 0 < test_size < 1 or c_value <= 0:
        raise ValueError('Require 0 < test_size < 1 and c_value > 0')
    for name, value in [('conda_setup', conda_setup), ('conda_env', conda_env)]:
        if (not isinstance(value, str) or not PurePosixPath(value).is_absolute()
                or '\n' in value or '\r' in value):
            raise ValueError(f'{name} must be an absolute server path')
    for name, value in [('account', account), ('run_tag', run_tag)]:
        if not isinstance(value, str) or re.fullmatch(r'[A-Za-z0-9_.-]+', value) is None:
            raise ValueError(f'{name} contains invalid characters')
    if (not isinstance(wall_time, str)
            or re.fullmatch(r'\d+:([0-5]\d):([0-5]\d)', wall_time) is None):
        raise ValueError('wall_time must have the form 100:00:00')


def _customize(source, replacements):
    """Replace unique one-line top-level settings, validating before any writes."""
    tree = ast.parse(source)
    category = [node for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == 'CATEGORY'
                        for target in node.targets)]
    if len(category) != 1 or ast.literal_eval(category[0].value) != CATEGORY:
        raise ValueError('Template must be discrete only')
    lines = source.splitlines(keepends=True)
    for name, value in replacements.items():
        assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == name
                               for target in node.targets)]
        if (len(assignments) != 1 or len(assignments[0].targets) != 1
                or assignments[0].lineno != assignments[0].end_lineno):
            raise ValueError(f'Template setting {name} requires one single-line assignment')
        rendered = f'Path({str(value)!r})' if name == 'PROJECT_ROOT' else repr(value)
        lines[assignments[0].lineno - 1] = f'{name} = {rendered}\n'
    customized = ''.join(lines)
    compile(customized, '<generated R1/S2 dot-line decoder>', 'exec')
    return customized


def _render_shell(key, python_name, bundle_dir):
    # Slurm executes a spool copy, so BASH_SOURCE cannot locate the bundle there.
    folder = shlex.quote(bundle_dir.resolve().as_posix())
    return f'''#!/bin/bash -l
#SBATCH --job-name=P-{key}
#SBATCH --output=outputs/out_{key}_%j.txt
#SBATCH --error=outputs/err_{key}_%j.txt
#SBATCH --time={wall_time}
#SBATCH --ntasks-per-node={ntasks_per_node}
#SBATCH --cpus-per-task={n_jobs}
#SBATCH --nodes={node}
#SBATCH --account={account}
#SBATCH --mem-per-cpu={mem}G
#SBATCH --chdir={folder}

set -eo pipefail
if [[ -n "${{SLURM_JOB_ID:-}}" ]]; then
    JOB_DIR={folder}
else
    JOB_DIR="$(cd -- "$(dirname -- "${{BASH_SOURCE[0]}}")" && pwd)"
fi
cd -- "$JOB_DIR"
source {shlex.quote(conda_setup)}
conda activate {shlex.quote(conda_env)}
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -u {shlex.quote(python_name)}
'''


def _submit_shell():
    return '''#!/bin/bash -l
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
while IFS= read -r script; do
    [[ -z "$script" ]] || sbatch "$script"
done < jobs.txt
'''


def _write_lf(path, content):
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(content)


def generate_subject_bundle(subject_list, target_dir=None):
    """Render one two-direction decoder per subject and snapshot its dependencies."""
    names = _validate_subjects(subject_list)
    _validate_configuration()
    output = (Path(target_dir) if target_dir is not None else Path(scripts_folder)).resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists; change run_tag or --output-dir: {output}')
    required = (Path(template), *(Path(path) for path in dependencies))
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing template/dependency files: {missing}')
    source = Path(template).read_text(encoding='utf-8-sig')
    dependency_sources = [(path.name, path.read_text(encoding='utf-8-sig'))
                          for path in required[1:]]
    artifacts = []
    for subject in names:
        key = f'{subject}_r1_to_s2_w1_dot_line_discrete'
        python_name = f'decode_{key}.py'
        settings = dict(sub=subject, n_jobs=n_jobs, n_splits=n_splits,
                        test_size=test_size, random_state=random_state,
                        c_value=c_value, max_iter=max_iter,
                        PROJECT_ROOT=Path(PROJECT_ROOT).resolve().as_posix())
        artifacts.append((python_name, _customize(source, settings),
                          f'proc_{key}.sh', _render_shell(key, python_name, output)))
    output.mkdir(parents=True, exist_ok=False)
    (output / 'outputs').mkdir()
    for name, content in dependency_sources:
        _write_lf(output / name, content)
    for python_name, python_source, shell_name, shell_source in artifacts:
        _write_lf(output / python_name, python_source)
        _write_lf(output / shell_name, shell_source)
    _write_lf(output / 'subjects.json', json.dumps(names, indent=2) + '\n')
    _write_lf(output / 'jobs.txt', ''.join(artifact[2] + '\n' for artifact in artifacts))
    _write_lf(output / 'submit_all.sh', _submit_shell())
    return output


def main(argv=None):
    global PROJECT_ROOT, CLEAN_EEG_ROOT, n_jobs, n_splits, test_size
    global random_state, c_value, max_iter
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subjects', nargs='+', default=subjects, metavar='SUBJECT',
                        help='auto, or a list such as sub18 sub19 (requires both locks)')
    parser.add_argument('--project-root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--output-dir', type=Path,
                        help='New directory; existing directories are never overwritten')
    parser.add_argument('--n-splits', type=int, default=n_splits)
    parser.add_argument('--n-jobs', type=int, default=n_jobs)
    parser.add_argument('--test-size', type=float, default=test_size)
    parser.add_argument('--random-state', type=int, default=random_state)
    parser.add_argument('--c-value', type=float, default=c_value)
    parser.add_argument('--max-iter', type=int, default=max_iter)
    args = parser.parse_args(argv)
    PROJECT_ROOT = args.project_root.resolve()
    CLEAN_EEG_ROOT = PROJECT_ROOT / 'data' / 'clean_discrete'
    n_jobs, n_splits, test_size = args.n_jobs, args.n_splits, args.test_size
    random_state, c_value, max_iter = args.random_state, args.c_value, args.max_iter
    selection = 'auto' if args.subjects in ('auto', ['auto']) else args.subjects
    output = args.output_dir
    if output is None:
        output = PROJECT_ROOT / 'scripts/py' / f'bash_r1_s2_dot_line_{run_tag}_discrete'
    try:
        _validate_configuration()
        names = discover_subjects(CLEAN_EEG_ROOT, selection)
        generated = generate_subject_bundle(names, output)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))
    print(f'Generated {len(names)} Python/shell pairs: {generated}')
    print('Each subject saves both directions separately; group analysis keeps them separate.')
    print('Submit: cd to that directory, then bash submit_all.sh')


if __name__ == '__main__':
    main()
