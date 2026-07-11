#!/usr/bin/env bash
# Grid 3-via (FedAvg/FedProx/SCAFFOLD) sobre Dirichlet K=8, fechando as sementes
# que faltam para dar variância a QP1 (ver ROADMAP.md, Fase 0):
#   alpha=0.5 -> sementes 1, 2   (s0 já existe em runs/fl_runs/paper_eniac/)
#   alpha=0.3 -> sementes 0, 1, 2 (regime extremo, ainda não rodado)
# Config idêntica à bateria s0: R=10, E=15, SGD lr0=0.01, batch 64, eval em val.
# 15 corridas no total; ETA ~8h cada (~5 dias na GTX 1080 Ti).
# Resumível: pula corrida cujo history.json já tem 10 rounds.
#
# Uso (background, com inhibit de sleep):
#   cd experiments/fed_yolo
#   systemd-inhibit --what=sleep:idle:handle-lid-switch \
#     --who=fl-K8-dir-grid --why='K=8 dirichlet grid' --mode=block \
#     nohup bash fl/chains/K8_dirichlet_grid.sh > runs/fl_runs/chain_K8_dir_grid.log 2>&1 &
set -uo pipefail

FED="${FED:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$FED"
mkdir -p "$FED/runs/fl_runs"

VENV="${VENV:-$FED/../../.venv}"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

# Modo: log (default p/ background) | tee (tqdm vivo) | tty (foreground sem log)
MODE="${MODE:-log}"

# Combos a rodar: "<alpha_decimal> <tag> <seed>"
COMBOS=(
    "0.5 05 1"
    "0.5 05 2"
    "0.3 03 0"
    "0.3 03 1"
    "0.3 03 2"
)

run_one() {
    local EXP=$1 SEED=$2 NAME=$3
    shift 3
    local EXTRA=("$@")
    local RUN_DIR="$FED/runs/fl_runs/${NAME}"
    local LOG="$FED/runs/fl_runs/${NAME}.log"

    # Resumir: pular se já existe history.json completo (10 rounds).
    if [ -f "$RUN_DIR/history.json" ] && \
       [ "$(grep -o '"round"' "$RUN_DIR/history.json" 2>/dev/null | wc -l)" -ge 10 ]; then
        echo "[$(date '+%F %T')] SKIP $NAME (history.json já tem 10 rounds)"
        return 0
    fi

    echo "=========================================================="
    echo "[$(date '+%F %T')] BEGIN $NAME (exp=$EXP seed=$SEED) mode=$MODE"
    echo "  args: ${EXTRA[*]}"
    echo "=========================================================="
    rm -f ../data/auair/*.cache 2>/dev/null
    local CMD=(python fl/fed_avg.py --exp "$EXP" --rounds 10 --local-epochs 15
               --batch 64 --eval-on val --name "$NAME" --seed "$SEED"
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

for combo in "${COMBOS[@]}"; do
    read -r ALPHA TAG SEED <<< "$combo"
    EXP="dirichlet_alpha${ALPHA}_K8_s${SEED}"
    # s0 sem sufixo (convenção dos runs existentes), demais com _s<seed>
    if [ "$SEED" = "0" ]; then SUF=""; else SUF="_s${SEED}"; fi

    run_one "$EXP" "$SEED" "fedavg_dir${TAG}_K8${SUF}"   --algorithm fedavg
    run_one "$EXP" "$SEED" "fedprox_dir${TAG}_K8${SUF}"  --algorithm fedprox  --mu 0.01
    run_one "$EXP" "$SEED" "scaffold_dir${TAG}_K8${SUF}" --algorithm scaffold
done

echo "=========================================================="
echo "[$(date '+%F %T')] CHAIN K=8 DIRICHLET GRID COMPLETE"
echo "=========================================================="
