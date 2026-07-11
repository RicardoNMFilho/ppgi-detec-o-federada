#!/usr/bin/env bash
# Baseline centralizado Faster R-CNN R50-FPN em AU-AIR.
# Encadeia: setup_auair.sh (idempotente) → baseline_fasterrcnn.py
#
# Saída em runs/<NAME>/{results.csv,test_metrics.json,weights/{best,last}.pt}
#
# Uso:
#   bash scripts/run_baseline_rcnn.sh                       # 50 ep, batch 4
#   EPOCHS=30 BATCH=8 bash scripts/run_baseline_rcnn.sh     # ajustável
#   nohup bash scripts/run_baseline_rcnn.sh > /tmp/baseline_rcnn.log 2>&1 &
set -uo pipefail

FED="${FED:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export FED
cd "$FED"

VENV="${VENV:-$FED/../../.venv}"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

# --- Passo 1: garantir dataset (idempotente) ---
echo "==> [setup] verificando dataset AU-AIR"
if [ ! -f "$FED/data/auair/train.txt" ] \
   || [ ! -f "$FED/data/auair/labels/.converted" ]; then
    bash "$FED/scripts/setup_auair.sh"
else
    echo "    [skip] dataset pronto"
fi

# --- Passo 2: rodar baseline centralizado ---
EPOCHS="${EPOCHS:-50}"
BATCH="${BATCH:-4}"
LR="${LR:-0.005}"
NAME="${NAME:-baseline_fasterrcnn_${EPOCHS}ep}"

mkdir -p "$FED/runs"
echo "==> [train] Faster R-CNN: $EPOCHS épocas, batch $BATCH, lr $LR → runs/$NAME"
python "$FED/scripts/baseline_fasterrcnn.py" \
    --epochs "$EPOCHS" --batch "$BATCH" --lr "$LR" \
    --num-workers 4 --name "$NAME" --device cuda:0 --seed 0

echo "==> [ok] baseline R-CNN concluído: $FED/runs/$NAME"
