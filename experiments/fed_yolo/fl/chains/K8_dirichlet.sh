#!/usr/bin/env bash
# Chain 3-via para a partição Dirichlet alpha=0.5 K=8 seed 0.
# Config alinhada com FedPylot: R=10, E=15, SGD lr0=0.01, batch 64.
# Paralelo direto da bateria natural: FedAvg/FedProx/SCAFFOLD.
# ETA ~25h.
#
# Uso (background, com inhibit de sleep):
#   systemd-inhibit --what=sleep:idle:handle-lid-switch \
#     --who=fl-K8-dir --why='K=8 dirichlet 3-way' --mode=block \
#     bash fl/chains/K8_dirichlet.sh > runs/fl_runs/chain_K8_dirichlet.log 2>&1 &
set -uo pipefail

FED="${FED:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$FED"
mkdir -p "$FED/runs/fl_runs"

VENV="${VENV:-$FED/../../.venv}"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

EXP="dirichlet_alpha0.5_K8_s0"

# Modo de execução:
#   tee (default): tqdm vivo no terminal + log em runs/fl_runs/<NAME>.log
#   log: silencioso, só no log
#   tty: foreground sem log
MODE="${MODE:-tee}"

run_one() {
    local NAME=$1
    shift
    local EXTRA=("$@")
    local LOG="$FED/runs/fl_runs/${NAME}.log"
    echo "=========================================================="
    echo "[$(date '+%F %T')] BEGIN $NAME (exp=$EXP)  mode=$MODE"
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
        *)   echo "[erro] MODE inválido: $MODE (use tee|log|tty)"; exit 2 ;;
    esac
    local RC=$?
    if [ "$RC" -eq 0 ]; then
        echo "[$(date '+%F %T')] OK   $NAME"
    else
        echo "[$(date '+%F %T')] FAIL $NAME (exit=$RC)"
    fi
}

run_one "fedavg_dir05_K8"   --algorithm fedavg
run_one "fedprox_dir05_K8"  --algorithm fedprox  --mu 0.01
run_one "scaffold_dir05_K8" --algorithm scaffold

echo "=========================================================="
echo "[$(date '+%F %T')] CHAIN K=8 DIRICHLET COMPLETE"
echo "=========================================================="
