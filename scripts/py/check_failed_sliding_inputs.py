#!/usr/bin/env python3
"""Read original subject/group audit files; no decoding or statistics are run."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import numpy as np


def scalar(archive,key):
    if key not in archive.files:
        return '<missing>'
    value=np.asarray(archive[key])
    return value.item() if value.size==1 else f'array{value.shape}'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[2])
    root=parser.parse_args().project_root
    print('READ ONLY: no models, statistics or files will be written.')
    for category in ('discrete','nondiscrete'):
        print('\nDOT/LINE CATEGORY:',category)
        base=root/'results'/('group_dot_line_cross_'+category)
        for lock in ('s1','s2'):
            for target in ('acc1','acc2','w1'):
                for direction in ('dot_to_line','line_to_dot'):
                    key=f'{lock}_{target}_{direction}_sliding'
                    counts={}; reasons=Counter()
                    for status in ('included','skipped','rejected'):
                        path=base/key/f'{status}_subjects_{category}.csv'
                        if not path.is_file():
                            counts[status]='MISSING_AUDIT'
                            continue
                        with path.open(encoding='utf-8-sig',newline='') as stream:
                            rows=list(csv.DictReader(stream))
                        counts[status]=len(rows)
                        if status!='included':
                            reasons.update(str(row.get('reason','<missing reason>')) for row in rows)
                    print(key,counts)
                    for reason,n in reasons.most_common(2):
                        print(' ',n,'x',reason)
    print('\nNONDISCRETE HARD: original subject status/message and label counts')
    base=root/'results'/'decoding_confidence_by_difficulty_nondiscrete'
    files=sorted(base.rglob('sub*_confidence_by_difficulty_scores_nondiscrete.npz'))
    print('INPUT:',base,'exists:',base.is_dir(),'files:',len(files))
    reasons=Counter(); labels=Counter(); samples=[]
    for path in files:
        try:
            with np.load(path,allow_pickle=False) as archive:
                for prefix in ('t1_resp_conf_hard','t2_stim_conf_hard'):
                    reasons[(prefix,str(scalar(archive,prefix+'_status')),
                             str(scalar(archive,prefix+'_message')))]+=1
                if 'y_conf' in archive.files and 'y_difficulty' in archive.files:
                    y=np.asarray(archive['y_conf']); hard=np.asarray(archive['y_difficulty'])==1
                    if y.shape!=hard.shape:
                        raise ValueError('y_conf/y_difficulty shape mismatch')
                    counts=dict(zip(*np.unique(y[hard],return_counts=True)))
                    labels[str({str(k):int(v) for k,v in counts.items()})]+=1
                    if len(samples)<5:
                        samples.append((path.parent.name,scalar(archive,'sub2_w1'),
                                        scalar(archive,'difficulty_threshold'),counts))
        except Exception as exc:
            print('READ_ERROR:',path,type(exc).__name__,str(exc))
    for item,n in sorted(reasons.items()):
        print(n,'x',*item,sep=' | ')
    print('HARD_LABEL_COUNTS (subjects with each 0/1 count pattern):',dict(labels))
    print('EXAMPLES (subject, w1, difficulty_threshold, hard labels):',samples)


if __name__=='__main__':
    main()
