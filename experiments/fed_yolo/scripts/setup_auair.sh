#!/usr/bin/env bash
# Setup AU-AIR: baixa zips do Google Drive, extrai, converte para YOLO e gera
# splits 70/15/15 (seed 42). Idempotente: pula etapas já feitas.
#
# Uso:
#   bash scripts/setup_auair.sh
set -euo pipefail

# Google Drive file-ids (fonte: https://fmi-data-index.github.io/au_air.html)
FRAMES_ID="1pJ3xfKtHiTdysX5G3dxqKTdGESOBYCxJ"
ANNOT_ID="1boGF0L6olGe_Nu7rd1R8N7YmQErCb0xA"

FED="${FED:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DATA="$FED/data/auair"          # symlink → /data/ricardo.filho/datasets/auair
RAW="$DATA/raw"
IMAGES="$DATA/images"
LABELS="$DATA/labels"
cd "$FED"

VENV="${VENV:-$FED/../../.venv}"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

# gdown (Drive downloader) é dep transitiva opcional; instala se faltar
python -c "import gdown" 2>/dev/null || pip install --no-cache-dir gdown

echo "==> [1/4] baixando AU-AIR do Google Drive em $RAW/"
mkdir -p "$RAW"
if [ ! -f "$RAW/frames.zip" ] && [ ! -f "$RAW/.frames_extracted" ]; then
    gdown --id "$FRAMES_ID" -O "$RAW/frames.zip"
else
    echo "    [skip] frames.zip presente (ou já extraído)"
fi
if [ ! -f "$RAW/annotations.json" ] && [ ! -f "$RAW/annotations.zip" ]; then
    gdown --id "$ANNOT_ID" -O "$RAW/annotations.dl"
    # Drive pode entregar zip ou json direto; detecta pelo magic
    if file "$RAW/annotations.dl" | grep -qi zip; then
        mv "$RAW/annotations.dl" "$RAW/annotations.zip"
        unzip -o "$RAW/annotations.zip" -d "$RAW/"
    else
        mv "$RAW/annotations.dl" "$RAW/annotations.json"
    fi
fi

echo "==> [2/4] extraindo frames em $IMAGES/"
if [ -f "$RAW/.frames_extracted" ]; then
    echo "    [skip] .frames_extracted marker presente"
else
    if [ -f "$RAW/frames.zip" ]; then
        unzip -q -o "$RAW/frames.zip" -d "$IMAGES/"
        # AU-AIR zip tem subdir "images/" interno; se for o caso, sobe os arquivos
        if [ -d "$IMAGES/images" ]; then
            mv "$IMAGES/images/"* "$IMAGES/"
            rmdir "$IMAGES/images"
        fi
        touch "$RAW/.frames_extracted"
        # economiza ~50 GB removendo o zip pós-extração (descomente p/ liberar)
        # rm "$RAW/frames.zip"
    else
        echo "    [erro] frames.zip não encontrado em $RAW/"
        exit 1
    fi
fi
echo "    $(ls "$IMAGES" | wc -l) imagens em $IMAGES/"

echo "==> [3/4] convertendo anotações JSON → YOLO em $LABELS/"
ANNOT_JSON="$RAW/annotations.json"
if [ ! -f "$ANNOT_JSON" ]; then
    # fallback: procura recursivamente em raw/
    ANNOT_JSON=$(find "$RAW" -name "annotations.json" -type f | head -1)
fi
if [ -z "$ANNOT_JSON" ] || [ ! -f "$ANNOT_JSON" ]; then
    echo "    [erro] annotations.json não encontrado em $RAW/"
    exit 1
fi
if [ -f "$LABELS/.converted" ]; then
    echo "    [skip] .converted marker presente"
else
    python scripts/auair2yolo.py \
        --annotations "$ANNOT_JSON" \
        --labels-dir "$LABELS" \
        --telemetry-csv "$DATA/frame_telemetry.csv"
    touch "$LABELS/.converted"
fi

echo "==> [4/4] gerando splits 70/15/15 (seed 42) em $DATA/{train,val,test}.txt"
if [ -f "$DATA/train.txt" ] && [ -f "$DATA/val.txt" ] && [ -f "$DATA/test.txt" ]; then
    echo "    [skip] splits já existem"
else
    python - "$DATA" "$IMAGES" <<'PY'
import sys, random
from pathlib import Path
data = Path(sys.argv[1])
images = Path(sys.argv[2])
all_imgs = sorted(p.name for p in images.glob("*.jpg"))
random.Random(42).shuffle(all_imgs)
n = len(all_imgs)
n_tr = int(n * 0.70); n_va = int(n * 0.15)
tr = all_imgs[:n_tr]
va = all_imgs[n_tr:n_tr + n_va]
te = all_imgs[n_tr + n_va:]
for name, lst in [("train.txt", tr), ("val.txt", va), ("test.txt", te)]:
    (data / name).write_text("\n".join(str(images.resolve() / f) for f in lst) + "\n")
print(f"    {n} imgs → train {len(tr)} | val {len(va)} | test {len(te)}")
PY
fi

echo "==> SETUP AU-AIR concluído."
echo "    images: $IMAGES"
echo "    labels: $LABELS"
echo "    splits: $DATA/{train,val,test}.txt"
