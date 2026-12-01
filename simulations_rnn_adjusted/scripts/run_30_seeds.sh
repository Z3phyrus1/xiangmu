#!/usr/bin/env bash
set -u

# Run from the scripts directory:
#   cd scripts
#   GPU_IDS=0,1,2,3 bash run_30_seeds.sh
#
# Each seed is a complete chain:
#   pretrain -> simulation
# Different seeds run in parallel across the GPUs listed in GPU_IDS.
# Default: GPU 0 only, therefore one seed at a time.

START_SEED=${START_SEED:-1}
END_SEED=${END_SEED:-30}
GPU_IDS=${GPU_IDS:-0}
PYTHON_BIN=${PYTHON_BIN:-python}

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
N_GPU=${#GPUS[@]}

if [ "$N_GPU" -lt 1 ]; then
    echo "No GPU id supplied."
    exit 1
fi

mkdir -p ../logs

echo "Seeds: ${START_SEED}-${END_SEED}"
echo "GPUs:  ${GPU_IDS}"
echo "Python: ${PYTHON_BIN}"

seed=$START_SEED
while [ "$seed" -le "$END_SEED" ]; do
    pids=()
    launched=()

    for gpu in "${GPUS[@]}"; do
        if [ "$seed" -gt "$END_SEED" ]; then
            break
        fi

        current_seed=$seed
        log_file="../logs/seed_${current_seed}.log"
        echo "[launch] seed=${current_seed} gpu=${gpu} log=${log_file}"

        (
            export CUDA_VISIBLE_DEVICES="$gpu"
            export RANDOM_SEED="$current_seed"
            echo "===== seed ${current_seed}: pretrain ====="
            "$PYTHON_BIN" 0.0.0.pretrain.py
            echo "===== seed ${current_seed}: simulation ====="
            "$PYTHON_BIN" 1.1.0.RNN_simulation.py
            echo "===== seed ${current_seed}: done ====="
        ) > "$log_file" 2>&1 &

        pids+=("$!")
        launched+=("$current_seed")
        seed=$((seed + 1))
    done

    failed=0
    for i in "${!pids[@]}"; do
        if ! wait "${pids[$i]}"; then
            echo "[FAILED] seed=${launched[$i]} -- see ../logs/seed_${launched[$i]}.log"
            failed=1
        else
            echo "[done] seed=${launched[$i]}"
        fi
    done

    if [ "$failed" -ne 0 ]; then
        echo "One or more seeds failed in this batch. Stopping before launching more seeds."
        exit 1
    fi
done

echo "All requested seeds finished."
