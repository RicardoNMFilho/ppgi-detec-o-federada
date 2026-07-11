#!/usr/bin/env bash
# Chain K=8: 3 partições × 3 sementes = 9 corridas federadas (FedAvg).
#   - Dirichlet alpha=0.5, K=8, seeds 0/1/2
#   - Dirichlet alpha=0.3, K=8, seeds 0/1/2
#   - Natural by-session, K=8 (1 voo/cliente; mesmo partição, treino com 3 seeds)
#
# Cada run é independente; falha em uma não bloqueia as outras. ETA por run
# análogo aos K=5 anteriores; em K=8 cada cliente tem menos amostras, portanto
# o passo local é mais rápido, mas o número de clientes por round aumenta.
#
# Uso (background, com inhibit de sleep):
#   systemd-inhibit --what=sleep:idle:handle-lid-switch \
#     --who=fl-K8 --why='K=8 chain' --mode=block \
#     bash fl/run_chain_K8.sh > runs/fl_runs/chain_K8.log 2>&1 &
set -uo pipefail

FED="${FED:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$FED"
mkdir -p "$FED/runs/fl_runs"

# venv na raiz do repo (..../ppgi-detec-o-federada/.venv)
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

# Dirichlet alpha=0.5, K=8
run_one "dirichlet_alpha0.5_K8_s0"  "fedavg_dir05_K8_s0"  0
run_one "dirichlet_alpha0.5_K8_s1"  "fedavg_dir05_K8_s1"  1
run_one "dirichlet_alpha0.5_K8_s2"  "fedavg_dir05_K8_s2"  2

# Dirichlet alpha=0.3, K=8
run_one "dirichlet_alpha0.3_K8_s0"  "fedavg_dir03_K8_s0"  0
run_one "dirichlet_alpha0.3_K8_s1"  "fedavg_dir03_K8_s1"  1
run_one "dirichlet_alpha0.3_K8_s2"  "fedavg_dir03_K8_s2"  2

# Natural by-session (1 voo por cliente — feature/quality/quantity skew real)
run_one "natural_bysession_K8"      "fedavg_natbs_K8_s0"  0
run_one "natural_bysession_K8"      "fedavg_natbs_K8_s1"  1
run_one "natural_bysession_K8"      "fedavg_natbs_K8_s2"  2

echo "=========================================================="
echo "[$(date '+%F %T')] CHAIN K=8 COMPLETE"
echo "=========================================================="
