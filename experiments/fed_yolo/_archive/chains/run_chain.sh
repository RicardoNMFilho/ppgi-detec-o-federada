#!/usr/bin/env bash
# Roda 6 corridas federadas sequenciais (3 sementes × 2 partições) e agrega.
# Cada run é independente; falha em uma não bloqueia as outras.
#
# Uso (background):
#   nohup bash fl/run_chain.sh > runs/fl_runs/chain.log 2>&1 &
set -uo pipefail

FED="${FED:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
LOG="$FED/runs/fl_runs/chain.log"
cd "$FED"

VENV="${VENV:-$FED/../../.venv}"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

run_one() {
    local EXP=$1
    local NAME=$2
    local SEED=$3
    echo "=========================================================="
    echo "[$(date '+%F %T')] BEGIN $NAME (exp=$EXP, seed=$SEED)"
    echo "=========================================================="
    rm -f data/auair/*.cache 2>/dev/null
    python fl/fed_avg.py \
        --exp "$EXP" \
        --rounds 50 --local-epochs 1 --batch 16 \
        --eval-on val --name "$NAME" --seed "$SEED" \
        > "$FED/runs/fl_runs/${NAME}.log" 2>&1
    local RC=$?
    if [ $RC -eq 0 ]; then
        echo "[$(date '+%F %T')] OK   $NAME"
    else
        echo "[$(date '+%F %T')] FAIL $NAME (exit=$RC)"
    fi
}

# Ordem: Dirichlet 3 sementes -> altitude (quantile é fixa, mas variamos seed do treino)
run_one "dirichlet_alpha0.5_K5_s1"  "fedavg_dir05_s1"     1
run_one "dirichlet_alpha0.5_K5_s2"  "fedavg_dir05_s2"     2
run_one "altitude_quantile_K5"       "fedavg_altq_s0"     0
run_one "altitude_quantile_K5"       "fedavg_altq_s1"     1
run_one "altitude_quantile_K5"       "fedavg_altq_s2"     2

echo "=========================================================="
echo "[$(date '+%F %T')] CHAIN COMPLETE"
echo "=========================================================="
