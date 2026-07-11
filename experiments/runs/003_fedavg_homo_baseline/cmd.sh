#!/usr/bin/env bash
# Risk-3 baseline: FedAvg sobre CIFAR-10 IID (--partition=homo) por 20 rodadas.
# Pass = acurácia final >=70% (sanity check de regressão numérica do port para Torch 2).
# ETA: ~80 min na RTX 1000 Ada.
set -euo pipefail

EXP_ROOT=/home/ricardo.filho/workspace/ppgi-detec-o-federada/experiments
RUN_DIR=$EXP_ROOT/runs/003_fedavg_homo_baseline
mkdir -p "$RUN_DIR"

source $HOME/miniforge3/etc/profile.d/conda.sh
conda activate niid-bench

cd "$EXP_ROOT/repos/NIID-Bench"
git rev-parse HEAD > "$RUN_DIR/git_sha.txt"

python experiments.py \
    --model=simple-cnn \
    --dataset=cifar10 \
    --alg=fedavg \
    --lr=0.01 \
    --batch-size=64 \
    --epochs=10 \
    --n_parties=10 \
    --rho=0.9 \
    --comm_round=20 \
    --partition=homo \
    --beta=0.5 \
    --device=cuda:0 \
    --datadir="$EXP_ROOT/data/" \
    --logdir="$RUN_DIR/" \
    --noise=0 \
    --sample=1 \
    --init_seed=0 \
    2>&1 | tee "$RUN_DIR/stdout.log"
