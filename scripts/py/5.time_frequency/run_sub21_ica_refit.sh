#!/bin/bash -l
#SBATCH --job-name=ICA-verify-sub21
#SBATCH --account=ChenQi_13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=5G
#SBATCH --time=100:00:00
#SBATCH --chdir=/home/ChenQi_13/xiangmu/scripts/py/5.time_frequency
#SBATCH --output=/home/ChenQi_13/xiangmu/scripts/py/5.time_frequency/ica_refit_logs/out_sub21_%j.txt
#SBATCH --error=/home/ChenQi_13/xiangmu/scripts/py/5.time_frequency/ica_refit_logs/err_sub21_%j.txt

set -euo pipefail

# Server settings; use the historical job's settings copy when available.
PROJECT=/home/ChenQi_13/xiangmu
TFR_ENV=/home/ChenQi_13/miniconda3/envs/tfr_env
TFR_PY="${TFR_ENV}/bin/python"
SETTINGS="${PROJECT}/scripts/py/1.preprocessing/common_settings.py"
OUTPUT_ROOT="${PROJECT}/results/tfr_ica_refit_verified"
N_JOBS="${SLURM_CPUS_PER_TASK:-4}"

source /home/ChenQi_13/miniconda3/etc/profile.d/conda.sh
conda activate "${TFR_ENV}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

"${TFR_PY}" -I -c "import sys,mne; print(sys.executable); print('MNE:',mne.__version__); assert hasattr(mne.Epochs,'compute_tfr')"
"${TFR_PY}" -u "${PROJECT}/scripts/py/5.time_frequency/0.0.refit_ica_and_verify.py" \
    --subject sub21 --category discrete --n-jobs "${N_JOBS}" \
    --raw-root "${PROJECT}/data/eeg/sub21" \
    --audit-root "${PROJECT}/data/clean_EEG" \
    --settings-path "${SETTINGS}" --output-root "${OUTPUT_ROOT}"
