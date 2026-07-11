#!/usr/bin/env bash
# Chain SCAFFOLD validation (Karimireddy et al. 2020) cross-regime K=8.
# Roda SCAFFOLD pós-fix de reorg+lr-variavel sob (i) natural por sessão e
# (ii) Dirichlet alpha=0.5 seed 0. Espera-se SCAFFOLD ~ FedAvg em Dirichlet
# (label-skew puro, sem inconsistência de objetivo) e SCAFFOLD > FedAvg em
# natural (feature-skew → drift > 0).
#
# Config alinhada ao paper:
#   R = 10 rounds, E = 15 local epochs, SGD lr0=0.01 momentum=0.937, batch 64.
#
# ETA: ~50 min/round × 10 = ~8h por corrida → ~17h total na 1080 Ti.
#
# Uso:
#   systemd-inhibit --what=sleep:idle:handle-lid-switch \
#     --who=fl-K8-scaffold --why='K=8 SCAFFOLD validation' --mode=block \
#     bash fl/chains/K8_scaffold_validation.sh > runs/fl_runs/chain_K8_scaffold.log 2>&1 &
set -uo pipefail

FED="${FED:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$FED"
mkdir -p "$FED/runs/fl_runs"

VENV="${VENV:-$FED/../../.venv}"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

MODE="${MODE:-tee}"

run_one() {
    local EXP=$1
    local NAME=$2
    local LOG="$FED/runs/fl_runs/${NAME}.log"
    echo "=========================================================="
    echo "[$(date '+%F %T')] BEGIN $NAME (exp=$EXP) mode=$MODE"
    echo "=========================================================="
    rm -f ../data/auair/*.cache 2>/dev/null
    local CMD=(python fl/fed_avg.py --exp "$EXP" --rounds 10 --local-epochs 15
               --batch 64 --eval-on val --name "$NAME" --seed 0
               --optimizer SGD --lr0 0.01 --close-mosaic 0
               --algorithm scaffold)
    case "$MODE" in
        tee) if [ -t 1 ]; then
                 script -q -e -f -c "${CMD[*]}" "$LOG"
             else
                 script -q -e -f -c "${CMD[*]}" "$LOG" > /dev/null
             fi ;;
        log) "${CMD[@]}" > "$LOG" 2>&1 ;;
        tty) "${CMD[@]}" ;;
        *)   echo "[erro] MODE invalido: $MODE (use tee|log|tty)"; exit 2 ;;
    esac
    local RC=$?
    if [ "$RC" -eq 0 ]; then
        echo "[$(date '+%F %T')] OK   $NAME"
    else
        echo "[$(date '+%F %T')] FAIL $NAME (exit=$RC)"
    fi
}

# Natural: feature-skew (1 voo/cliente) → SCAFFOLD deve corrigir drift
run_one "natural_bysession_K8"     "scaffold_natbs_K8"
# Dirichlet 0.5: label-skew puro → SCAFFOLD ~ FedAvg (cross-check)
run_one "dirichlet_alpha0.5_K8_s0" "scaffold_dir05_K8"

echo "=========================================================="
echo "[$(date '+%F %T')] CHAIN K=8 SCAFFOLD VALIDATION COMPLETE"
echo "=========================================================="
