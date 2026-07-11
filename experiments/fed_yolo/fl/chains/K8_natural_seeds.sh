#!/usr/bin/env bash
# Chain 3-via natural com seeds adicionais (s1, s2) para variância.
# Repete FedAvg, FedProx e SCAFFOLD na partição natural por sessão de voo K=8
# com sementes 1 e 2 (s0 já consta em paper_eniac).
#
# Config alinhada ao paper: R=10, E=15, SGD lr0=0.01, batch=64.
# A partição natural é determinística; a seed afeta inicialização de dropout,
# embaralhamento de mini-batches do Ultralytics e ordem de cliente sequencial.
#
# ETA estimada por run: FedAvg ~8h, FedProx ~8h, SCAFFOLD ~11h.
# Total: 2 × (8 + 8 + 11) = ~54h ≈ 2,3 dias.
set -uo pipefail

FED="${FED:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$FED"
mkdir -p "$FED/runs/fl_runs"

VENV="${VENV:-$FED/../../.venv}"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

MODE="${MODE:-log}"
EXP="natural_bysession_K8"

run_one() {
    local NAME=$1
    local SEED=$2
    shift 2
    local EXTRA=("$@")
    local LOG="$FED/runs/fl_runs/${NAME}.log"
    echo "=========================================================="
    echo "[$(date '+%F %T')] BEGIN $NAME (exp=$EXP, seed=$SEED) mode=$MODE"
    echo "  args: ${EXTRA[*]}"
    echo "=========================================================="
    rm -f ../data/auair/*.cache 2>/dev/null
    local CMD=(python fl/fed_avg.py --exp "$EXP" --rounds 10 --local-epochs 15
               --batch 64 --eval-on val --name "$NAME" --seed "$SEED"
               --optimizer SGD --lr0 0.01 --close-mosaic 0
               "${EXTRA[@]}")
    case "$MODE" in
        log) "${CMD[@]}" > "$LOG" 2>&1 ;;
        tty) "${CMD[@]}" ;;
        *)   echo "[erro] MODE invalido"; exit 2 ;;
    esac
    local RC=$?
    if [ "$RC" -eq 0 ]; then
        echo "[$(date '+%F %T')] OK   $NAME"
    else
        echo "[$(date '+%F %T')] FAIL $NAME (exit=$RC)"
    fi
}

# Seed 1
run_one "fedavg_natbs_K8_s1"   1 --algorithm fedavg
run_one "fedprox_natbs_K8_s1"  1 --algorithm fedprox --mu 0.01
run_one "scaffold_natbs_K8_s1" 1 --algorithm scaffold

# Seed 2
run_one "fedavg_natbs_K8_s2"   2 --algorithm fedavg
run_one "fedprox_natbs_K8_s2"  2 --algorithm fedprox --mu 0.01
run_one "scaffold_natbs_K8_s2" 2 --algorithm scaffold

echo "=========================================================="
echo "[$(date '+%F %T')] CHAIN K=8 NATURAL SEEDS COMPLETE"
echo "=========================================================="
