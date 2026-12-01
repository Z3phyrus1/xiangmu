"""Generate one self-contained customized Python/SLURM shell per subject."""
import ast
from pathlib import Path
import re
from shutil import copy2
import shlex
import json
import math

CATEGORY='nondiscrete'
subjects='auto'
n_splits=100
n_repeats=20
n_jobs=4
test_size=.2
random_state=12345
c_value=1.
max_iter=3000
run_tag='stage1'
conda_setup='/home/ChenQi_13/miniconda3/etc/profile.d/conda.sh'
conda_env='/home/ChenQi_13/miniconda3/envs/decoding_env'
account='ChenQi_13'
wall_time='100:00:00'

FOLDER=Path(__file__).resolve().parent
PROJECT_ROOT=FOLDER.parents[2]
CLEAN_ROOT=PROJECT_ROOT/'data'/('clean_'+CATEGORY)
TEMPLATE=FOLDER/'40.0.single_subject_confidence_pfi_stages.py'
DEPENDENCIES=tuple(FOLDER/(n+'.py') for n in
    ('common_settings','eeg_baseline','utils','analysis_layout','temporal_inputs','cross_generalization_inputs'))
SCRIPTS_FOLDER=FOLDER.parent/f'bash_confidence_pfi_stages_{run_tag}_{CATEGORY}'


def discover_subjects(root,selection='auto'):
    if selection=='auto':
        selection=[p.name for p in Path(root).iterdir() if p.is_dir() and
                   re.fullmatch(r'sub\d+',p.name) and any(p.glob('clean_epochs_task1_ICA_*.fif'))]
    names=[selection] if isinstance(selection,str) else list(selection)
    if not names or len(set(names))!=len(names) or any(re.fullmatch(r'sub\d+',s) is None for s in names):
        raise ValueError('Choose distinct subjects, e.g. sub18; auto needs clean FIF files')
    return sorted(names,key=lambda s:int(s[3:]))


def _customize(source,settings):
    tree=ast.parse(source)
    lines=source.splitlines(keepends=True)
    for key,value in settings.items():
        nodes=[n for n in tree.body if isinstance(n,ast.Assign) and len(n.targets)==1
               and isinstance(n.targets[0],ast.Name) and n.targets[0].id==key]
        if len(nodes)!=1 or nodes[0].lineno!=nodes[0].end_lineno:
            raise ValueError('Template needs one literal assignment: '+key)
        lines[nodes[0].lineno-1]=f'{key} = {value!r}\n'
    text=''.join(lines)
    compile(text,'generated PFI','exec')
    return text


def generate_subject_bundle(names,target_dir=None):
    names=discover_subjects(CLEAN_ROOT,names)
    settings=dict(n_splits=n_splits,n_repeats=n_repeats,n_jobs=n_jobs,test_size=test_size,
                  random_state=random_state,c_value=c_value,max_iter=max_iter)
    for key in ('n_splits','n_repeats','n_jobs','max_iter','random_state'):
        value=settings[key]
        if type(value) is not int or value<(0 if key=='random_state' else 1):
            raise ValueError('Invalid '+key)
    if (random_state>=2**32 or not math.isfinite(test_size) or not 0<test_size<1
            or not math.isfinite(c_value) or c_value<=0
            or re.fullmatch(r'[A-Za-z0-9_.-]+',account) is None
            or re.fullmatch(r'\d+:[0-5]\d:[0-5]\d',wall_time) is None):
        raise ValueError('Invalid model/server settings')
    out=Path(target_dir) if target_dir is not None else SCRIPTS_FOLDER
    if out.exists():
        raise FileExistsError('Existing job directory: '+str(out)+'; change run_tag')
    if any(not p.is_file() for p in (TEMPLATE,*DEPENDENCIES)):
        raise FileNotFoundError('Missing PFI template or local v2 dependencies')
    source=TEMPLATE.read_text(encoding='utf-8-sig')
    category_nodes=[n for n in ast.parse(source).body if isinstance(n,ast.Assign)
                    and any(isinstance(t,ast.Name) and t.id=='CATEGORY' for t in n.targets)]
    if len(category_nodes)!=1 or ast.literal_eval(category_nodes[0].value)!=CATEGORY:
        raise ValueError('Wrong category template')
    artifacts=[]
    for subject in names:
        key=f'{subject}_s1_to_s2_w1_pfi_stages_{CATEGORY}'
        python='decode_'+key+'.py'
        shell=f'''#!/bin/bash -l
#SBATCH --job-name=PFI-{subject}-{CATEGORY}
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
python3 -u {shlex.quote(python)}
'''
        artifacts.append((python,_customize(source,dict(sub=subject,**settings)),'proc_'+key+'.sh',shell))
    out.mkdir(parents=True)
    (out/'outputs').mkdir()
    for dep in DEPENDENCIES:
        copy2(dep,out/dep.name)
    for py,code,sh,shell in artifacts:
        for name,text in ((py,code),(sh,shell)):
            with (out/name).open('w',encoding='utf-8',newline='\n') as f:
                f.write(text)
    (out/'subjects.json').write_text(json.dumps(dict(schema='pfi-stage-jobs-v1',category=CATEGORY,
        subjects=names,settings=settings),indent=2),encoding='utf-8')
    return out


def main():
    names=discover_subjects(CLEAN_ROOT,subjects)
    print('Generated',len(names),'Python/shell pairs:',generate_subject_bundle(names))


if __name__=='__main__':
    main()
