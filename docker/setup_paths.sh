#!/usr/bin/env bash
# Make the committed AU-AIR partitions usable inside the container.
#
# The repo ships per-client data.yaml and train/val/test.txt lists with the
# ORIGINAL author's ABSOLUTE host paths. This script rewrites them to the
# container paths and repoints the images/labels/raw symlinks to the mounted
# dataset (/data/auair). Idempotent — safe to run more than once.
#
# Run it once, inside the container, after mounting your AU-AIR dataset:
#   bash docker/setup_paths.sh
#
# Override the source prefixes if your checkout used different ones:
#   OLD_REPO=... OLD_STORE=... bash docker/setup_paths.sh
set -euo pipefail

# Original absolute prefixes baked into the committed files.
OLD_REPO="${OLD_REPO:-/home/ricardo.filho/workspace/ppgi-detec-o-federada}"
OLD_STORE="${OLD_STORE:-/data/ricardo.filho/datasets/auair}"

# Container targets (see docker-compose.yml volume mounts).
NEW_REPO="${NEW_REPO:-/workspace}"
NEW_STORE="${NEW_STORE:-/data/auair}"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AUAIR="$REPO/experiments/data/auair"

echo "==> repo prefix : $OLD_REPO  ->  $NEW_REPO"
echo "==> store prefix: $OLD_STORE -> $NEW_STORE"

# 1) Repoint the dataset symlinks to the mounted store.
echo "==> [1/3] fixing images/labels/raw symlinks -> $NEW_STORE"
for sub in images labels raw; do
    ln -sfn "$NEW_STORE/$sub" "$AUAIR/$sub"
    echo "    $AUAIR/$sub -> $NEW_STORE/$sub"
done

# 2) Rewrite absolute repo paths in every data.yaml.
echo "==> [2/3] rewriting data.yaml paths"
n_yaml=0
while IFS= read -r -d '' f; do
    sed -i "s|$OLD_REPO|$NEW_REPO|g" "$f"
    n_yaml=$((n_yaml + 1))
done < <(find "$REPO/experiments" -name "data.yaml" -print0)
echo "    $n_yaml data.yaml files"

# 3) Rewrite the image-store prefix in every train/val/test list.
echo "==> [3/3] rewriting train/val/test.txt image paths"
n_txt=0
while IFS= read -r -d '' f; do
    sed -i "s|$OLD_STORE|$NEW_STORE|g; s|$OLD_REPO|$NEW_REPO|g" "$f"
    n_txt=$((n_txt + 1))
done < <(find "$AUAIR" \( -name "train.txt" -o -name "val.txt" \
            -o -name "test.txt" -o -name "warmup.txt" \) -print0)
echo "    $n_txt list files"

echo "==> done. Sanity check:"
echo "    images -> $(readlink -f "$AUAIR/images" || echo '??')"
first_list="$AUAIR/partitions/natural_bysession_K8/client_0/train.txt"
[ -f "$first_list" ] && echo "    sample image path: $(head -1 "$first_list")"
