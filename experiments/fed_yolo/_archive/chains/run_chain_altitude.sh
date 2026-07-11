#!/usr/bin/env bash
# Roda 3 corridas federadas sequenciais sob a partição altitude_quantile_K5
# (FedAvg, FedProx, SCAFFOLD), com seed 0. Equivalente do experimento Dir(0,5)
# já concluído, mas sob feature-skew real (telemetria de altitude).
#
# Uso (background, com inhibit de sleep):
#   systemd-inhibit --what=sleep:idle:handle-lid-switch \
#     --who=fl-altitude --why='altitude chain (3 algos)' --mode=block \
#     bash fl/run_chain_altitude.sh > runs/fl_runs/chain_altitude.log 2>&1 &
set -uo pipefail

FED="${FED:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$FED"

VENV="${VENV:-$FED/../../.venv}"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

EXP="altitude_quantile_K5"

run_one() {
    local NAME=$1
    shift
    local EXTRA=("$@")
    echo "=========================================================="
    echo "[$(date '+%F %T')] BEGIN $NAME"
    echo "  args: --algorithm ${EXTRA[*]}"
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

run_one "fedavg_altq_s0"   --algorithm fedavg
run_one "fedprox_altq_s0"  --algorithm fedprox --mu 0.01
run_one "scaffold_altq_s0" --algorithm scaffold --scaffold-lr 0.000833

echo "=========================================================="
echo "[$(date '+%F %T')] CHAIN ALTITUDE COMPLETE"
echo "=========================================================="
