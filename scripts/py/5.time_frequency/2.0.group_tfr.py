"""Separate category group maps, averaging subject power equally; no contrast test."""
import argparse
import json
from pathlib import Path
import sys
from tfr_common import PROJECT_ROOT,run_group,invalidate_group,publication_lock

categories=('discrete','nondiscrete')
run_tag='raw_power1'


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--category',nargs='+',choices=['discrete','nondiscrete'],default=list(categories))
    p.add_argument('--subjects',nargs='+')
    p.add_argument('--project-root',type=Path,default=PROJECT_ROOT)
    p.add_argument('--run-tag',default=run_tag)
    p.add_argument('--no-channel-plots',action='store_true')
    a=p.parse_args(argv);errors=0
    for category in a.category:
        try:
            if a.subjects is None:
                path=a.project_root/'scripts/py'/f'bash_tfr_{a.run_tag}_{category}'/'subjects.json'
                d=json.loads(path.read_text(encoding='utf-8'))
                if d.get('schema')!='tfr-cohort-v1' or d.get('category')!=category:
                    raise ValueError('Wrong cohort manifest schema/category')
                names=d['subjects']
            else:
                names=a.subjects
            run_group(category,names,project_root=a.project_root,plot_channels=not a.no_channel_plots)
        except Exception as exc:
            with publication_lock(a.project_root,category):
                invalidate_group(a.project_root,category,str(exc),status='error')
            print('[ERROR] '+category+': '+str(exc),file=sys.stderr,flush=True);errors+=1
    return int(errors>0)


if __name__=='__main__':
    sys.exit(main())
