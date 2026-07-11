#!/usr/bin/env bash
# Chain FedBN (Li 2021) cross-regime para AU-AIR K=8.
# Roda FedBN sob (i) natural por sessão de voo (regime que dominou o paper
# ENIAC e onde SCAFFOLD colapsou) e (ii) Dirichlet alpha=0.5 (regime canônico).
# Hipótese central: FedBN deve fechar a maior parte do gap de ~10pp ao teto
# centralizado (0.365) na partição natural por conter o drift de BN; sob
# Dirichlet, deve performar próximo a FedAvg (sem BN drift relevante).
#
# Config alinhada ao paper ENIAC (FedPylot 2024, FL-JSDDC 2026):
#   R = 10 rounds, E = 15 local epochs, SGD lr0=0.01, batch 64, momentum 0.937.
#
# ETA estimada: ~50 min/round x 10 = ~8h por corrida -> ~17h total na GTX 1080 Ti.
#
# Pré-requisitos:
#   - partitioning/gen_K8_partitions.sh + fl/prepare_K8.sh executados antes
#   - checkpoints last/best/round_NNN.pt serão salvos em runs/fl_runs/<NAME>/weights/
#   - per_class será capturado em runs/fl_runs/<NAME>/history.json
#
# Uso (background, com inhibit de sleep):
#   systemd-inhibit --what=sleep:idle:handle-lid-switch \
#     --who=fl-K8-fedbn --why='K=8 FedBN cross-regime' --mode=block \
#     bash fl/chains/K8_fedbn.sh > runs/fl_runs/chain_K8_fedbn.log 2>&1 &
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
    rm -f data/auair/*.cache 2>/dev/null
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

# --- Partição natural por sessão de voo (teste primário da hipótese) ---
run_one "natural_bysession_K8"   "fedbn_natbs_K8"   --algorithm fedbn

# --- Partição Dirichlet alpha=0.5 (cross-check: BN drift deve ser pequeno) ---
run_one "dirichlet_alpha0.5_K8_s0" "fedbn_dir05_K8" --algorithm fedbn

echo "=========================================================="
echo "[$(date '+%F %T')] CHAIN K=8 FEDBN COMPLETE"
echo "=========================================================="
