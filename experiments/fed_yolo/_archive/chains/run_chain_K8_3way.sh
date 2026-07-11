#!/usr/bin/env bash
# Chain 3-via K=8 para refazer §4.3 do paper ENIAC com voos como clientes.
# 3 algoritmos (FedAvg/FedProx/SCAFFOLD) × 3 partições (Dir 0.5, Dir 0.3,
# natural by-session) = 9 corridas com seed 0.
#
# Pré-requisitos: bash partitioning/gen_K8_partitions.sh + bash fl/prepare_K8.sh
#
# Uso (background, com inhibit de sleep):
#   systemd-inhibit --what=sleep:idle:handle-lid-switch \
#     --who=fl-K8-3way --why='K=8 3-way chain' --mode=block \
#     bash fl/run_chain_K8_3way.sh > runs/fl_runs/chain_K8_3way.log 2>&1 &
set -uo pipefail

FED="${FED:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$FED"
mkdir -p "$FED/runs/fl_runs"

VENV="${VENV:-$FED/../../.venv}"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

run_one() {
    local EXP=$1
    local NAME=$2
    shift 2
    local EXTRA=("$@")
    echo "=========================================================="
    echo "[$(date '+%F %T')] BEGIN $NAME (exp=$EXP)"
    echo "  args: ${EXTRA[*]}"
    echo "=========================================================="
    rm -f data/auair/*.cache 2>/dev/null
    python fl/fed_avg.py \
        --exp "$EXP" \
        --rounds 50 --local-epochs 1 --batch 16 \
        --eval-on val --name "$NAME" --seed 0 \
        "${EXTRA[@]}" \
        > "$FED/runs/fl_runs/${NAME}.log" 2>&1
    local RC=$?
    if [ $RC -eq 0 ]; then
        echo "[$(date '+%F %T')] OK   $NAME"
    else
        echo "[$(date '+%F %T')] FAIL $NAME (exit=$RC)"
    fi
}

# --- Partição 1: Dirichlet alpha=0.5 K=8 (label-skew moderado) ---
EXP="dirichlet_alpha0.5_K8_s0"
run_one "$EXP" "fedavg_dir05_K8"   --algorithm fedavg
run_one "$EXP" "fedprox_dir05_K8"  --algorithm fedprox  --mu 0.01
run_one "$EXP" "scaffold_dir05_K8" --algorithm scaffold --scaffold-lr 0.000833

# --- Partição 2: Dirichlet alpha=0.3 K=8 (label-skew severo) ---
EXP="dirichlet_alpha0.3_K8_s0"
run_one "$EXP" "fedavg_dir03_K8"   --algorithm fedavg
run_one "$EXP" "fedprox_dir03_K8"  --algorithm fedprox  --mu 0.01
run_one "$EXP" "scaffold_dir03_K8" --algorithm scaffold --scaffold-lr 0.000833

# --- Partição 3: Natural by-session (8 voos → 1 voo/cliente; skew real composto) ---
EXP="natural_bysession_K8"
run_one "$EXP" "fedavg_natbs_K8"   --algorithm fedavg
run_one "$EXP" "fedprox_natbs_K8"  --algorithm fedprox  --mu 0.01
run_one "$EXP" "scaffold_natbs_K8" --algorithm scaffold --scaffold-lr 0.000833

echo "=========================================================="
echo "[$(date '+%F %T')] CHAIN K=8 3-WAY COMPLETE"
echo "=========================================================="
