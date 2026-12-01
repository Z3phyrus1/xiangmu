"""Audit frozen 46.1 jobs, including every subject's w1 subset status."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd


def audit(job_dir, root):
    job_dir, root = Path(job_dir).resolve(), Path(root).resolve()
    manifest = json.loads((job_dir/'manifest.json').read_text(encoding='utf-8'))
    digest = hashlib.sha256((job_dir/'definition.json').read_bytes()).hexdigest()
    if digest != manifest['rule_sha256'] or manifest['category'] not in ('discrete','nondiscrete'):
        raise ValueError('Manifest and frozen definition differ')
    category = manifest['category']
    rows = []
    for subject in manifest['subjects']:
        for lock in manifest['locks']:
            for target in manifest['targets']:
                key = f'{subject}_{lock}_{target}_behavior_difficulty_{category}.npz'
                path = root/'results'/('decoding_behavior_difficulty_'+category)/digest[:12]/subject/key
                row = dict(category=category,subject=subject,lock=lock,target=target,file=str(path))
                try:
                    with np.load(path,allow_pickle=False) as p:
                        for field, expected in [('subject',subject),('category',category),('lock',lock),
                                                ('target',target),('rule_sha256',digest)]:
                            if p[field].item() != expected:
                                raise ValueError('Wrong '+field)
                        for side in ('hard','easy'):
                            row[side+'_status'] = str(p[side+'_status'].item())
                            for field in ('n_trials','class_counts'):
                                name=side+'_'+field
                                value=p[name].tolist() if name in p else None
                                row[name]=json.dumps(value) if isinstance(value,list) else value
                            row[side+'_reason']=str(p[side+'_message'].item()) if side+'_message' in p else ''
                        row['label_definition']=str(p['label_definition'].item()) if 'label_definition' in p else ''
                        if any(row[s+'_status'] not in ('done','skipped') for s in ('hard','easy')):
                            row['task_status']='incomplete_or_error'
                            row['error']=str(p['error'].item()) if 'error' in p else 'Pending/interrupted job'
                        else:
                            row['task_status']='completed'
                except FileNotFoundError:
                    row.update(task_status='missing',error='No result file yet')
                except Exception as error:
                    row.update(task_status='invalid',error=repr(error))
                row['paired_estimable']=(target != 'w1' and row.get('hard_status')=='done'
                                          and row.get('easy_status')=='done')
                rows.append(row)
    frame=pd.DataFrame(rows)
    frame.to_csv(job_dir/'subject_status.csv',index=False)
    confidence=frame.loc[frame.target=='w1'].copy()
    confidence.to_csv(job_dir/'w1_status.csv',index=False)
    lines=['w1 hard/easy paired ROC AUC is mathematically not estimable for every subject.',
           'Both labels and difficulty are thresholds of Task1 abs1; at least one side is single-class.',
           'Estimable individual sides are retained. Missing/error jobs are reported separately.','']
    for row in confidence.to_dict('records'):
        lines.append(f"{row['subject']} {row['lock']}: task={row['task_status']}; "
                     f"hard={row.get('hard_status','unavailable')} ({row.get('hard_reason','')}); "
                     f"easy={row.get('easy_status','unavailable')} ({row.get('easy_reason','')})")
    (job_dir/'w1_unpaired_subjects.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    done=int((frame.task_status=='completed').sum())
    print(f'{category}: completed subject jobs {done}/{len(frame)}; paired acc1/acc2 jobs {int(frame.paired_estimable.sum())}')
    print('W1 per-subject/lock report:',job_dir/'w1_status.csv')
    if len(confidence):
        print(confidence[['subject','lock','task_status','hard_status','easy_status']].reindex(
            columns=['subject','lock','task_status','hard_status','easy_status']).to_string(index=False)
              if {'hard_status','easy_status'} <= set(confidence.columns) else 'W1 files have not arrived yet.')
    return frame


def check_run(run, root):
    run=Path(run)
    records=json.loads((run/'submission.json').read_text(encoding='utf-8'))
    ids=[str(job) for record in records for job in record['jobs'].values()]
    print('Run:',run)
    print('QUEUED/RUNNING JOBS (an empty queue does not prove success):',flush=True)
    result=subprocess.run(['squeue','-a','-r','-j',','.join(ids),'-o','%.20i %.24j %.10T %.12M %R'],check=False)
    if result.returncode:
        print('Queue query unavailable or IDs have left the queue; inspect results and logs below.')
    for record in records:
        audit(record['job_dir'],root)
        manifest=json.loads((Path(record['job_dir'])/'manifest.json').read_text(encoding='utf-8'))
        group_root=Path(root)/'results'/('group_behavior_difficulty_'+record['category'])/manifest['rule_sha256'][:12]
        states={}
        for lock in manifest['locks']:
            for target in manifest['targets']:
                path=group_root/f'{lock}_{target}_behavior_difficulty'/'status.json'
                try:
                    status=json.loads(path.read_text(encoding='utf-8'))['status']
                except FileNotFoundError:
                    status='not_started'
                except (ValueError,KeyError):
                    status='unreadable'
                states[status]=states.get(status,0)+1
        print('Group condition states:',json.dumps(states,sort_keys=True))
        print('Group and array logs:',Path(record['job_dir'])/'outputs')
    print('Audit-job logs:',run/'logs')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/home/ChenQi_13/xiangmu'))
    group=p.add_mutually_exclusive_group()
    group.add_argument('--job-dir',type=Path)
    group.add_argument('--run',type=Path)
    a=p.parse_args()
    if a.job_dir:
        frame=audit(a.job_dir,a.root)
        if not (frame.task_status=='completed').all():
            raise SystemExit(1)
    else:
        pointer=a.root/'scripts/py/latest_behavior_difficulty_run.txt'
        if a.run is None and not pointer.is_file():
            p.error('No run record: '+str(pointer)+'; submit_behavior_difficulty_slurm.sh has not prepared a run yet')
        run=a.run or Path(pointer.read_text(encoding='utf-8').strip())
        check_run(run,a.root)
