#!/usr/bin/env bash
# Pipeline pós-download: extrai → converte para YOLO → particiona Dirichlet → plota.
# Idempotente: pula etapas já feitas.
set -euo pipefail

FED_ROOT=/home/ricardo.filho/workspace/ppgi-detec-o-federada/experiments/fed_yolo
DATA=$FED_ROOT/data/visdrone
cd "$DATA"

echo "==> [1/4] extraindo zips"
for f in VisDrone2019-DET-train.zip VisDrone2019-DET-val.zip VisDrone2019-DET-test-dev.zip; do
    DIR="${f%.zip}"
    if [ -d "$DIR" ]; then
        echo "    [skip] $DIR já existe"
    else
        echo "    [unzip] $f"
        unzip -q "$f"
    fi
done

echo "==> [2/4] convertendo anotações VisDrone -> YOLO"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate niid-bench  # reaproveita env que tem Pillow + tqdm + numpy
python "$FED_ROOT/scripts/visdrone2yolo.py" \
    "$DATA/VisDrone2019-DET-train" \
    "$DATA/VisDrone2019-DET-val" \
    "$DATA/VisDrone2019-DET-test-dev"

echo "==> [3/4] gerando partições Dirichlet (treino, K=10)"
mkdir -p "$FED_ROOT/partitioning/results"
for ALPHA in 0.5 0.3; do
    OUT="$FED_ROOT/partitioning/results/partition_K10_alpha${ALPHA}_s0.json"
    if [ -f "$OUT" ]; then
        echo "    [skip] $OUT"
    else
        python "$FED_ROOT/partitioning/dirichlet.py" \
            --labels-dir "$DATA/VisDrone2019-DET-train/labels" \
            --n-clients 10 --alpha "$ALPHA" --seed 0 \
            --n-classes 10 --out "$OUT"
    fi
done

echo "==> [4/4] plotando histogramas das partições"
for J in $FED_ROOT/partitioning/results/partition_*.json; do
    python "$FED_ROOT/scripts/plot_partition.py" "$J"
done

echo "==> CONCLUÍDO. Artefatos:"
ls -la "$FED_ROOT/partitioning/results/"
