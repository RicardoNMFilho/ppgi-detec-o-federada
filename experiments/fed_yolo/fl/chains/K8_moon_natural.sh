#!/usr/bin/env bash
# Chain MOON (Li et al. 2021) SOMENTE partição natural por sessão de voo K=8.
# MOON é especializado em feature-skew (a hipótese central do paper) — se
# vencer no regime natural, valida a tese; se não vencer, fortalece também
# (sinaliza que SCAFFOLD foi a opção certa, não toda variante "model-contrastive").
#
# Decisão sobre Dirichlet (cross-check) fica para após este resultado.
#
# Config alinhada ao paper: R=10, E=15, SGD lr0=0.01, batch=64.
# MOON: mu=5 (peso contrastivo), T=0.5 (temperatura softmax) — defaults Li 2021.
#
# Custo: 3 forwards por batch (current + global frozen + prev frozen).
# ETA estimada: ~28h (vs ~10h do SCAFFOLD).
set -uo pipefail

FED="${FED:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$FED"
mkdir -p "$FED/runs/fl_runs"

VENV="${VENV:-$FED/../../.venv}"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

MODE="${MODE:-log}"
MOON_MU="${MOON_MU:-1.0}"
MOON_T="${MOON_T:-0.5}"

run_one() {
    local EXP=$1
    local NAME=$2
    local LOG="$FED/runs/fl_runs/${NAME}.log"
    echo "=========================================================="
    echo "[$(date '+%F %T')] BEGIN $NAME (exp=$EXP) mu=$MOON_MU T=$MOON_T mode=$MODE"
    echo "=========================================================="
    rm -f ../data/auair/*.cache 2>/dev/null
    local CMD=(python fl/driver.py --exp "$EXP" --rounds 10 --local-epochs 15
               --batch 64 --eval-on val --name "$NAME" --seed 0
               --optimizer SGD --lr0 0.01 --close-mosaic 0
               --algorithm moon --moon-mu "$MOON_MU" --moon-temperature "$MOON_T")
    case "$MODE" in
        log) "${CMD[@]}" > "$LOG" 2>&1 ;;
        tty) "${CMD[@]}" ;;
        *)   echo "[erro] MODE invalido: $MODE (use log|tty)"; exit 2 ;;
    esac
    local RC=$?
    if [ "$RC" -eq 0 ]; then
        echo "[$(date '+%F %T')] OK   $NAME"
    else
        echo "[$(date '+%F %T')] FAIL $NAME (exit=$RC)"
    fi
}

run_one "natural_bysession_K8" "moon_natbs_K8"

echo "=========================================================="
echo "[$(date '+%F %T')] CHAIN K=8 MOON NATURAL COMPLETE"
echo "=========================================================="
