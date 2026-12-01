#!/usr/bin/env bash
#SBATCH --job-name=abs2
#SBATCH --output=outputs/out.txt
#SBATCH --error=outputs/err.txt
#SBATCH --time=100:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=30
#SBATCH --nodes=1
#SBATCH --account=ChenQi_13
#SBATCH --mem-per-cpu=5G


conda activate decoding_env
cd $SLURM_SUBMIT_DIR
python3 19.0.decoding_sliding_all_gateabs2.py
