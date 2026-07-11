#!/usr/bin/env bash
# Template para SCAFFOLD em CIFAR-10 com Dirichlet alpha=0.5.
# Uso: bash template_scaffold.sh <SEED>
# OBS: SCAFFOLD usa ~2x VRAM por causa das variáveis de controle.
# Se OOM com batch=64, cair para --batch-size=32 e documentar a deviação.
set -euo pipefail
SEED=${1:-0}

EXP_ROOT=/home/ricardo.filho/workspace/ppgi-detec-o-federada/experiments
case $SEED in
    0) RUN_NUM=010 ;;
    1) RUN_NUM=011 ;;
    2) RUN_NUM=012 ;;
    *) echo "Seed inválida (use 0/1/2)"; exit 1 ;;
esac
RUN_DIR=$EXP_ROOT/runs/${RUN_NUM}_scaffold_dir05_s${SEED}
mkdir -p "$RUN_DIR"

source $HOME/miniforge3/etc/profile.d/conda.sh
conda activate niid-bench

cd "$EXP_ROOT/repos/NIID-Bench"
git rev-parse HEAD > "$RUN_DIR/git_sha.txt"

python experiments.py \
    --model=simple-cnn \
    --dataset=cifar10 \
    --alg=scaffold \
    --lr=0.01 \
    --batch-size=64 \
    --epochs=10 \
    --n_parties=10 \
    --rho=0.9 \
    --comm_round=50 \
    --partition=noniid-labeldir \
    --beta=0.5 \
    --device=cuda:0 \
    --datadir="$EXP_ROOT/data/" \
    --logdir="$RUN_DIR/" \
    --noise=0 \
    --sample=1 \
    --init_seed=$SEED \
    2>&1 | tee "$RUN_DIR/stdout.log"
