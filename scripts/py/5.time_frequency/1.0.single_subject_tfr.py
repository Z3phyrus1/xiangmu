"""Reconstruct long S1/S2 epochs with saved ICA; save trial-wise raw power."""
import argparse
from pathlib import Path
from tfr_common import PROJECT_ROOT,run_subject,inspect_inputs,json_text

sub='sub21'
category='discrete'
# None follows project_root/data/eeg and project_root/figures/preprocessing_dual.
raw_root=None
ica_root=None
n_jobs=4
batch_size=16
plot_channels=True


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--subject',default=sub)
    p.add_argument('--category',choices=['discrete','nondiscrete'],default=category)
    p.add_argument('--project-root',type=Path,default=PROJECT_ROOT)
    p.add_argument('--raw-root',type=Path,default=raw_root)
    p.add_argument('--ica-root',type=Path,default=ica_root)
    p.add_argument('--n-jobs',type=int,default=n_jobs)
    p.add_argument('--batch-size',type=int,default=batch_size)
    p.add_argument('--no-channel-plots',action='store_true',default=not plot_channels)
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--check-inputs',action='store_true')
    a=p.parse_args(argv)
    if a.check_inputs:
        result=inspect_inputs(a.subject,a.category,project_root=a.project_root,raw_root=a.raw_root,ica_root=a.ica_root)
        print(json_text(result))
        return result
    return run_subject(a.subject,a.category,project_root=a.project_root,raw_root=a.raw_root,ica_root=a.ica_root,
        n_jobs=a.n_jobs,batch_size=a.batch_size,plot_channels=not a.no_channel_plots,overwrite=a.overwrite)


if __name__=='__main__':
    main()
