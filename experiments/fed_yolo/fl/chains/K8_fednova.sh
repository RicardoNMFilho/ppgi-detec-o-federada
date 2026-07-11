#!/usr/bin/env bash
# Chain FedNova (Wang et al. 2020) cross-regime para AU-AIR K=8.
# Roda FedNova sob (i) natural por sessão de voo e (ii) Dirichlet alpha=0.5
# (semente 0), com a mesma config do paper ENIAC.
#
# FedNova normaliza atualizações locais por a_i (effective steps com momentum)
# e agrega como w_new = w_global - coeff * d_total em vez de média ponderada.
# A motivação é corrigir a inconsistência de objetivo causada por clientes
# que treinam números diferentes de batches (no nosso caso, n_train varia de
# 535 a 4902 entre os 8 clientes na partição natural -> tau varia ~9x).
#
# Config alinhada ao paper:
#   R = 10 rounds, E = 15 local epochs, SGD lr0=0.01 momentum=0.937, batch 64.
#
# ETA estimada: ~50 min/round x 10 = ~8h por corrida -> ~17h total na 1080 Ti.
#
# Pré-requisitos:
#   - partitioning/gen_K8_partitions.sh + fl/prepare_K8.sh executados antes
#   - checkpoints last/best/round_NNN.pt serão salvos em runs/fl_runs/<NAME>/weights/
#   - per_class será capturado em runs/fl_runs/<NAME>/history.json
#
# Uso (background, com inhibit de sleep):
#   systemd-inhibit --what=sleep:idle:handle-lid-switch \
#     --who=fl-K8-fednova --why='K=8 FedNova cross-regime' --mode=block \
#     bash fl/chains/K8_fednova.sh > runs/fl_runs/chain_K8_fednova.log 2>&1 &
set -uo pipefail

FED="${FED:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$FED"
mkdir -p "$FED/runs/fl_runs"

VENV="${VENV:-$FED/../../.venv}"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

# Modo de execução: igual aos chains existentes
#   MODE=tee   (default) -> tqdm vivo + log
#   MODE=log              -> silencioso (nohup)
#   MODE=tty              -> stdout puro
MODE="${MODE:-tee}"

run_one() {
    local EXP=$1
    local NAME=$2
    shift 2
    local EXTRA=("$@")
    local LOG="$FED/runs/fl_runs/${NAME}.log"
    echo "=========================================================="
    echo "[$(date '+%F %T')] BEGIN $NAME (exp=$EXP) mode=$MODE"
    echo "  args: ${EXTRA[*]}"
    echo "=========================================================="
    rm -f ../data/auair/*.cache 2>/dev/null
    local CMD=(python fl/fed_avg.py --exp "$EXP" --rounds 10 --local-epochs 15
               --batch 64 --eval-on val --name "$NAME" --seed 0
               --optimizer SGD --lr0 0.01 --close-mosaic 0
               "${EXTRA[@]}")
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

# --- Partição natural por sessão de voo (teste primário) ---
# FedNova deve mostrar maior diferença frente ao FedAvg aqui porque tau varia
# muito entre clientes (535 a 4902 frames -> ~9x de razão), exatamente o
# regime em que a inconsistência de objetivo do FedAvg morde mais forte.
run_one "natural_bysession_K8"   "fednova_natbs_K8"   --algorithm fednova

# --- Partição Dirichlet alpha=0.5 (cross-check) ---
# Em Dirichlet o desbalanço de tau ainda existe (n_train varia entre clientes),
# mas a heterogeneidade dominante é label-skew. FedNova deve ficar próximo ao
# FedAvg neste regime.
run_one "dirichlet_alpha0.5_K8_s0" "fednova_dir05_K8" --algorithm fednova

echo "=========================================================="
echo "[$(date '+%F %T')] CHAIN K=8 FEDNOVA COMPLETE"
echo "=========================================================="
