#!/usr/bin/env bash
set -u

# Launch ALL requested seeds at once.
# Each seed keeps its internal order:
#   pretrain -> simulation
# Seeds are assigned to the listed GPUs in round-robin order.
# Default: seeds 1-32 across physical GPUs 0 and 1.
#
# Run from the scripts directory, for example:
#   nohup bash run_32_seeds_all_parallel.sh > ../logs/master_32.log 2>&1 &
#
# Optional overrides:
#   START_SEED=1 END_SEED=32 GPU_IDS=0,1 PYTHON_BIN=python bash run_32_seeds_all_parallel.sh

START_SEED=${START_SEED:-1}
END_SEED=${END_SEED:-32}
GPU_IDS=${GPU_IDS:-0,1}
PYTHON_BIN=${PYTHON_BIN:-python}

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
N_GPU=${#GPUS[@]}

if [ "$N_GPU" -lt 1 ]; then
    echo "No GPU id supplied."
    exit 1
fi

if [ "$START_SEED" -gt "$END_SEED" ]; then
    echo "START_SEED must be <= END_SEED."
    exit 1
fi

mkdir -p ../logs

echo "Seeds: ${START_SEED}-${END_SEED}"
echo "GPUs:  ${GPU_IDS}"
echo "Python: ${PYTHON_BIN}"
echo "Mode: launch ALL seeds concurrently"

pids=()
launched_seeds=()
launched_gpus=()

for seed in $(seq "$START_SEED" "$END_SEED"); do
    gpu_index=$(( (seed - START_SEED) % N_GPU ))
    gpu="${GPUS[$gpu_index]}"
    log_file="../logs/seed_${seed}.log"

    echo "[launch] seed=${seed} gpu=${gpu} log=${log_file}"

    (
        export CUDA_VISIBLE_DEVICES="$gpu"
        export RANDOM_SEED="$seed"

        echo "===== seed ${seed}: start ====="
        echo "RANDOM_SEED=${RANDOM_SEED}"
        echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
        echo "===== seed ${seed}: pretrain ====="

        "$PYTHON_BIN" 0.0.0.pretrain.py
        pretrain_status=$?
        if [ "$pretrain_status" -ne 0 ]; then
            echo "===== seed ${seed}: pretrain FAILED (exit=${pretrain_status}) ====="
            exit "$pretrain_status"
        fi

        echo "===== seed ${seed}: simulation ====="
        "$PYTHON_BIN" 1.1.0.RNN_simulation.py
        simulation_status=$?
        if [ "$simulation_status" -ne 0 ]; then
            echo "===== seed ${seed}: simulation FAILED (exit=${simulation_status}) ====="
            exit "$simulation_status"
        fi

        echo "===== seed ${seed}: done ====="
    ) > "$log_file" 2>&1 &

    pids+=("$!")
    launched_seeds+=("$seed")
    launched_gpus+=("$gpu")
done

echo "Launched ${#pids[@]} seed processes. Waiting for completion..."

failed=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
        echo "[done] seed=${launched_seeds[$i]} gpu=${launched_gpus[$i]}"
    else
        status=$?
        echo "[FAILED] seed=${launched_seeds[$i]} gpu=${launched_gpus[$i]} exit=${status} -- see ../logs/seed_${launched_seeds[$i]}.log"
        failed=1
    fi
done

if [ "$failed" -ne 0 ]; then
    echo "One or more seeds failed. Check the per-seed logs."
    exit 1
fi

echo "All requested seeds finished."
