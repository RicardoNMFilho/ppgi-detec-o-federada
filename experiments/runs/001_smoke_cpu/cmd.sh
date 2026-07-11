#!/usr/bin/env bash
# Smoke test (CPU): MNIST + simple-cnn + FedAvg + 2 rounds + 2 clientes.
# Pass = log mostra '>> Global Model Test accuracy' duas vezes e exit 0.
set -euo pipefail

EXP_ROOT=/home/ricardo.filho/workspace/ppgi-detec-o-federada/experiments
RUN_DIR=$EXP_ROOT/runs/001_smoke_cpu
mkdir -p "$RUN_DIR"

source $HOME/miniforge3/etc/profile.d/conda.sh
conda activate niid-bench

cd "$EXP_ROOT/repos/NIID-Bench"
git rev-parse HEAD > "$RUN_DIR/git_sha.txt"

CUDA_VISIBLE_DEVICES="" python experiments.py \
    --model=simple-cnn \
    --dataset=mnist \
    --alg=fedavg \
    --lr=0.01 \
    --batch-size=32 \
    --epochs=1 \
    --n_parties=2 \
    --rho=0.9 \
    --comm_round=2 \
    --partition=homo \
    --beta=0.5 \
    --device=cpu \
    --datadir="$EXP_ROOT/data/" \
    --logdir="$RUN_DIR/" \
    --noise=0 \
    --sample=1 \
    --init_seed=0 \
    2>&1 | tee "$RUN_DIR/stdout.log"
