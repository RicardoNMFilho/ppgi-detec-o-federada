#!/usr/bin/env bash
# Gera as partições K=8 para o experimento da qualificação:
#   - Dirichlet alpha=0.5, seeds {0,1,2}
#   - Dirichlet alpha=0.3, seeds {0,1,2}
#   - Natural by-session (1 voo por cliente; 8 voos totais → K=8 exato)
#
# Pré-requisitos: labels YOLO em data/auair/labels/ e telemetria em
# data/auair/frame_telemetry.csv. Saídas em partitioning/results/.
#
# Uso:
#   bash partitioning/gen_K8_partitions.sh
set -euo pipefail

FED="${FED:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$FED"

VENV="${VENV:-$FED/../../.venv}"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

LABELS="$FED/data/auair/labels"
TELEM="$FED/data/auair/frame_telemetry.csv"
OUT="$FED/partitioning/results"
mkdir -p "$OUT"

# --- Dirichlet K=8 × {alpha=0.5, alpha=0.3} × seeds {0,1,2} ---
for ALPHA in 0.5 0.3; do
    for SEED in 0 1 2; do
        NAME="auair_dirichlet_K8_alpha${ALPHA}_s${SEED}.json"
        echo "[gen] $NAME"
        python partitioning/dirichlet.py \
            --labels-dir "$LABELS" \
            --n-clients 8 --alpha "$ALPHA" --seed "$SEED" \
            --n-classes 8 \
            --out "$OUT/$NAME"
    done
done

# --- Natural by-session, K=8 (8 voos AU-AIR → 1 voo por cliente) ---
NAME="auair_natural_by-session_K8.json"
echo "[gen] $NAME (determinístico, sem seed)"
python partitioning/auair_natural.py \
    --telemetry-csv "$TELEM" \
    --labels-dir "$LABELS" \
    --n-clients 8 --strategy by-session --seed 0 \
    --out "$OUT/$NAME"

echo "[ok] partições K=8 geradas em $OUT/"
