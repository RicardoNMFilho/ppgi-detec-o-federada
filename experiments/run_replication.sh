#!/usr/bin/env bash
# Driver para a replicação (ordem ROUND-ROBIN / breadth-first):
# Para cada seed s, executa todos os 3 algoritmos antes de avançar.
# Vantagem: descobre problemas (OOM no SCAFFOLD, ordering anômala) cedo,
# e gera 1 linha completa da tabela de comparação a cada ~12h.
#
# Uso:
#   bash run_replication.sh [SEED_INICIO]
#     - sem argumentos: roda seeds 0, 1, 2 (todas)
#     - com argumento  : começa daquela seed (ex: 1 para retomar após s0 pronto)
#
# Para retomar após interrupção, comente as linhas dos runs já completos OU
# passe o número da seed que ainda falta:
#   bash run_replication.sh 1   # pula seed 0, faz seeds 1 e 2
set -uo pipefail

EXP_ROOT=/home/ricardo.filho/workspace/ppgi-detec-o-federada/experiments
START_SEED=${1:-0}
START_TS=$(date +%s)

run_one () {
    local SCRIPT=$1
    local SEED=$2
    local NAME=$(basename "$SCRIPT" .sh)_s${SEED}
    echo "============================================================"
    echo "[$(date)] STARTING $NAME"
    echo "============================================================"
    if bash "$SCRIPT" "$SEED"; then
        echo "[$(date)] OK $NAME"
    else
        echo "[$(date)] FAIL $NAME — abortando driver"
        return 1
    fi
}

# Round-robin: para cada seed, roda os 3 algoritmos antes de avançar.
# Ordem dentro da seed: FedAvg (mais leve) → FedProx → SCAFFOLD (maior risco OOM).
for SEED in 0 1 2; do
    if [ "$SEED" -lt "$START_SEED" ]; then
        echo "[$(date)] SKIP seed $SEED (< START_SEED=$START_SEED)"
        continue
    fi
    echo "============================================================"
    echo "[$(date)] === SEED $SEED — todos os algoritmos ==="
    echo "============================================================"
    run_one "$EXP_ROOT/runs/template_fedavg.sh"   "$SEED" || exit 1
    run_one "$EXP_ROOT/runs/template_fedprox.sh"  "$SEED" || exit 1
    run_one "$EXP_ROOT/runs/template_scaffold.sh" "$SEED" || exit 1
done

END_TS=$(date +%s)
ELAPSED_H=$(( (END_TS - START_TS) / 3600 ))
ELAPSED_M=$(( ((END_TS - START_TS) % 3600) / 60 ))
echo "============================================================"
echo "[$(date)] REPLICATION COMPLETE — total ${ELAPSED_H}h ${ELAPSED_M}m"
echo "============================================================"
