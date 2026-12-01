#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Sep  4 14:43:07 2026

@author: ChenQi_13
"""

import os,re
from glob import glob
from shutil import rmtree

def get_subject_dirs(clean_eeg_root):
    """
    获取 clean_EEG 目录下所有 sub* 被试文件夹。
    """
    subject_dirs = sorted(glob(os.path.join(clean_eeg_root, 'sub*')))
    subject_dirs = [d for d in subject_dirs if os.path.isdir(d)]

    def sub_number(path):
        name = os.path.basename(path)
        m = re.search(r'\d+', name)
        return int(m.group()) if m else 999999

    return sorted(subject_dirs, key=sub_number)

if __name__ == "__main__":
    working_dir = ''
    template = "19.0.decoding_sliding_gateabs2.py"
    
    clean_eeg_root = os.path.join(
        '..',
        '..',
        '..',
        'data',
        'clean_EEG',
    )
    subject_dirs = get_subject_dirs(clean_eeg_root)
    
    script_folder = '../bash_decoding'
    if not os.path.exists(script_folder):
        os.mkdir(script_folder)
    else:
        rmtree(script_folder)
        os.mkdir(script_folder)
    os.mkdir(f'{script_folder}/outputs')
    
    for idx,subject_dir in enumerate(subject_dirs):
        subj = subject_dir.split('/')[-1]
        new_script_name = os.path.join(script_folder,f'19.0.decoding_sub{subj}')
        with open(new_script_name,'w') as new_file:
            with open(template,'r') as old_file:
                for line in old_file:
                    if "# change sub" in line:
                        line = line.replace('0',f'{idx}')
                    
                    new_file.write(line)
                old_file.close()
            new_file.close()
            
        new_bash_script = os.path.join(script_folder,f"bash_sub{subj}")
        content = f'''#!/bin/bash
#SBATCH --job-name=P-{subj}
#SBATCH --output=outputs/out_{subj}.txt
#SBATCH --error=outputs/err_{subj}.txt
#SBATCH --time=100:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=20
#SBATCH --account=ChenQi_13
#SBATCH --mem-per-cpu={5}G

source activate decoding_env
cd $SLURM_SUBMIT_DIR
python3 {new_script_name}
'''

        with open(new_bash_script,'w') as f:
            f.write(content)
            f.close()
                
