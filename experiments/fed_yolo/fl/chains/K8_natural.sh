#!/usr/bin/env bash
# Chain 3-via para a partição natural_bysession_K8 (1 voo/cliente).
# Config alinhada com FedPylot (Quéméneur & Cherkaoui 2024):
#   R = 10 rounds, E = 15 local epochs, SGD lr0=0.01, batch 64.
# 3 corridas × seed 0 = FedAvg, FedProx (μ=0.01), SCAFFOLD.
#
# ETA estimada: ~50 min/round → ~8h/algo → ~25h total na GTX 1080 Ti.
#
# Uso (background, com inhibit de sleep):
#   systemd-inhibit --what=sleep:idle:handle-lid-switch \
#     --who=fl-K8-nat --why='K=8 natural 3-way' --mode=block \
#     bash fl/chains/K8_natural.sh > runs/fl_runs/chain_K8_natural.log 2>&1 &
set -uo pipefail

FED="${FED:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$FED"
mkdir -p "$FED/runs/fl_runs"

VENV="${VENV:-$FED/../../.venv}"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

EXP="natural_bysession_K8"

# Modo de execução:
#   MODE=tee   (default) → tqdm vivo no terminal + log em runs/fl_runs/<NAME>.log
#   MODE=log              → silencioso, só escreve no log (use com nohup)
#   MODE=tty              → puro stdout, sem log (foreground sem persistência)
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
        # script(1) cria um pty → tqdm anima e grava no log.
        # Em background, a stdout do script ecoaria toda a saída pro /tmp/chain.log
        # de novo (duplicado); redireciona pra /dev/null nesse caso.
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

run_one "fedavg_natbs_K8"   --algorithm fedavg
run_one "fedprox_natbs_K8"  --algorithm fedprox  --mu 0.01
run_one "scaffold_natbs_K8" --algorithm scaffold

echo "=========================================================="
echo "[$(date '+%F %T')] CHAIN K=8 NATURAL COMPLETE"
echo "=========================================================="
