#!/usr/bin/env bash
# Materializa as 7 partições K=8 em pastas client_<k>/ com train.txt + data.yaml.
# Pré-requisito: partitioning/gen_K8_partitions.sh já executado.
#
# Uso:
#   bash fl/prepare_K8.sh
set -euo pipefail

FED="${FED:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$FED"

VENV="${VENV:-$FED/../../.venv}"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

RES="$FED/partitioning/results"

prepare() {
    local JSON=$1
    local EXP=$2
    echo "[prep] $EXP  ←  $JSON"
    python fl/prepare_partition.py \
        --partition "$RES/$JSON" \
        --dataset auair \
        --exp "$EXP"
}

for ALPHA in 0.5 0.3; do
    for SEED in 0 1 2; do
        prepare "auair_dirichlet_K8_alpha${ALPHA}_s${SEED}.json" \
                "dirichlet_alpha${ALPHA}_K8_s${SEED}"
    done
done

prepare "auair_natural_by-session_K8.json" "natural_bysession_K8"

echo "[ok] partições materializadas em fl/partitions/"
