#!/usr/bin/env bash
# Chain MOON (Li, He & Song 2021) cross-regime para AU-AIR K=8.
# Roda MOON sob (i) natural por sessão de voo e (ii) Dirichlet alpha=0.5
# seed 0, com a mesma config dos demais algoritmos do paper.
#
# MOON adiciona termo contrastivo InfoNCE à loss local:
#   L = L_task + mu * (-log[ exp(sim(z, z_glob)/T) / (exp(sim(z, z_glob)/T)
#                                                  + exp(sim(z, z_prev)/T)) ])
# onde z = pool(SPPF) é a representação intermediária do cliente atual,
#       z_glob = pool(SPPF) do modelo global frozen no round t,
#       z_prev = pool(SPPF) do mesmo cliente no round t-1 (frozen).
#
# Como cada batch faz 3 forwards (current + global + prev frozen), o tempo
# por cliente sobe ~2-2.5x vs FedAvg. Hardware: 1080 Ti aguenta com folga
# (~25-30 min/round em K=8 natural ao invés de ~12 min).
#
# Config alinhada ao paper:
#   R = 10 rounds, E = 15 local epochs, SGD lr0=0.01, batch 64,
#   MOON: mu=5, T=0.5 (valores padrão da seção 4.1 do paper original).
#
# ETA estimada: ~30 min/round × 10 = ~5h por corrida → ~10h total na 1080 Ti.
#
# Uso (sem inhibit pois não foi autorizado neste host):
#   MODE=log nohup bash fl/chains/K8_moon.sh > runs/fl_runs/chain_K8_moon.log 2>&1 &
set -uo pipefail

FED="${FED:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$FED"
mkdir -p "$FED/runs/fl_runs"

VENV="${VENV:-$FED/../../.venv}"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

MODE="${MODE:-tee}"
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

run_one "natural_bysession_K8"     "moon_natbs_K8"
run_one "dirichlet_alpha0.5_K8_s0" "moon_dir05_K8"

echo "=========================================================="
echo "[$(date '+%F %T')] CHAIN K=8 MOON COMPLETE"
echo "=========================================================="
