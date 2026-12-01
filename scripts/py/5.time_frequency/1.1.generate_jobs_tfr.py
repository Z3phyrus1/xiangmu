"""Generate a customized Python and Bash-l Slurm file per subject/category."""
import ast
import json
from pathlib import Path
import re
import shlex
from shutil import copy2

categories=('discrete','nondiscrete')
subjects='auto'
run_tag='raw_power1'
n_jobs=4
batch_size=16
plot_channels=True
FOLDER=Path(__file__).resolve().parent
PROJECT_ROOT=FOLDER.parents[2]
raw_root=PROJECT_ROOT/'data/eeg'
ica_root=PROJECT_ROOT/'figures/preprocessing_dual'
conda_setup='/home/ChenQi_13/miniconda3/etc/profile.d/conda.sh'
conda_env='/home/ChenQi_13/miniconda3/envs/tfr_env'
account='ChenQi_13'
wall_time='100:00:00'


def discover_subjects(category,selection='auto',project_root=PROJECT_ROOT):
    root=Path(project_root)/'data'/('clean_'+category)
    if category not in ('discrete','nondiscrete') or not root.is_dir():
        raise ValueError('Missing clean category root: '+str(root))
    if selection=='auto':
        names=[p.name for p in root.iterdir() if p.is_dir() and re.fullmatch(r'sub\d+',p.name)
            and any(p.rglob('clean_epochs_task1_ICA_*.fif')) and any(p.rglob('clean_epochs_task2_ICA_*.fif'))]
    else:
        names=[selection] if isinstance(selection,str) else list(selection)
    if not names or len(set(names))!=len(names) or any(re.fullmatch(r'sub\d+',s) is None for s in names):
        raise ValueError('Need a unique nonempty subject selection with S1/S2 FIFs')
    return sorted(names,key=lambda s:int(s[3:]))


def customize(source,settings):
    tree=ast.parse(source);lines=source.splitlines(keepends=True)
    for key,value in settings.items():
        found=[n for n in tree.body if isinstance(n,ast.Assign) and len(n.targets)==1
               and isinstance(n.targets[0],ast.Name) and n.targets[0].id==key]
        if len(found)!=1 or found[0].lineno!=found[0].end_lineno:
            raise ValueError('Need one literal template assignment for '+key)
        lines[found[0].lineno-1]=f'{key} = {value!r}\n'
    text=''.join(lines);compile(text,'generated_tfr','exec')
    return text


def generate(category,names,target_dir=None):
    if category not in ('discrete','nondiscrete') or not names or len(set(names))!=len(names) or any(re.fullmatch(r'sub\d+',s) is None for s in names):
        raise ValueError('Invalid subject/category selection')
    if (type(n_jobs) is not int or n_jobs<1 or type(batch_size) is not int or batch_size<1
            or re.fullmatch(r'[A-Za-z0-9_.-]+',run_tag) is None
            or re.fullmatch(r'[A-Za-z0-9_.-]+',account) is None
            or re.fullmatch(r'\d+:[0-5]\d:[0-5]\d',wall_time) is None):
        raise ValueError('Invalid server/runtime settings')
    out=Path(target_dir) if target_dir is not None else FOLDER.parent/f'bash_tfr_{run_tag}_{category}'
    if out.exists():
        raise FileExistsError('Existing job folder; change run_tag: '+str(out))
    source=(FOLDER/'1.0.single_subject_tfr.py').read_text(encoding='utf-8-sig')
    artifacts=[]
    for subject in names:
        key=f'{subject}_{category}'
        py='tfr_'+key+'.py'
        code=customize(source,dict(sub=subject,category=category,raw_root=str(raw_root),ica_root=str(ica_root),
                                  n_jobs=n_jobs,batch_size=batch_size,plot_channels=plot_channels))
        shell=f'''#!/bin/bash -l
#SBATCH --job-name=TFR-{key}
#SBATCH --account={account}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={n_jobs}
#SBATCH --mem-per-cpu=5G
#SBATCH --time={wall_time}
#SBATCH --chdir={out.resolve()}
#SBATCH --output=outputs/out_{key}_%j.txt
#SBATCH --error=outputs/err_{key}_%j.txt
set -euo pipefail
if [[ -n "${{SLURM_JOB_ID:-}}" ]]; then
    cd -- {shlex.quote(str(out.resolve()))}
else
    cd -- "$(dirname -- "${{BASH_SOURCE[0]}}")"
fi
source {shlex.quote(conda_setup)}
conda activate {shlex.quote(conda_env)}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1
python3 -u {shlex.quote(py)}
'''
        artifacts.append((py,code,'proc_'+key+'.sh',shell))
    out.mkdir(parents=True);(out/'outputs').mkdir()
    copy2(FOLDER/'tfr_common.py',out/'tfr_common.py')
    for py,code,sh,shell in artifacts:
        for filename,text in ((py,code),(sh,shell)):
            with (out/filename).open('w',encoding='utf-8',newline='\n') as f:
                f.write(text)
    (out/'subjects.json').write_text(json.dumps(dict(schema='tfr-cohort-v1',category=category,subjects=names,
        raw_root=str(raw_root),ica_root=str(ica_root)),indent=2),encoding='utf-8')
    return out


def main():
    for category in categories:
        names=discover_subjects(category,subjects)
        print('Generated',len(names),'Python/shell pairs:',generate(category,names))


if __name__=='__main__':
    main()
