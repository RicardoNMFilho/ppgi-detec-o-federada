#!/usr/bin/env python3
"""Sanity check do conversor YOLO: sobrepõe bboxes nas imagens originais.

Para VisDrone e AU-AIR, escolhe N imagens aleatórias e desenha as bboxes
geradas pelo conversor. Saída: grid 2×N em yolo_sanity_check.png.

Se as caixas alinham com os objetos, o conversor está OK.
"""
import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

VISDRONE_CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]
AUAIR_CLASSES = [
    "Human", "Car", "Truck", "Van", "Motorbike", "Bicycle", "Bus", "Trailer",
]

CMAP = plt.get_cmap("tab10")


def draw_one(ax, img_path, label_path, class_names, title):
    with Image.open(img_path) as im:
        W, H = im.size
        ax.imshow(im)
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            xc, yc, w, h = map(float, parts[1:5])
            # YOLO normalizado -> pixel
            x = (xc - w/2) * W
            y = (yc - h/2) * H
            ww, hh = w * W, h * H
            color = CMAP(cls % 10)
            rect = patches.Rectangle((x, y), ww, hh, linewidth=1.2,
                                      edgecolor=color, facecolor="none")
            ax.add_patch(rect)
            label = class_names[cls] if cls < len(class_names) else f"C{cls}"
            ax.text(x, max(y-2, 0), label, fontsize=5, color="white",
                    bbox=dict(facecolor=color, edgecolor="none", pad=0.4))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-dataset", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path,
                    default=Path("partitioning/analysis/yolo_sanity_check.png"))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    fed = Path(".")  # rodar do diretório fed_yolo/
    vis_imgs = sorted((fed / "data/visdrone/VisDrone2019-DET-train/images").glob("*.jpg"))
    vis_lbls = fed / "data/visdrone/VisDrone2019-DET-train/labels"
    aua_imgs = sorted((fed / "data/auair/images").glob("*.jpg"))
    aua_lbls = fed / "data/auair/labels"

    vis_sample = rng.sample(vis_imgs, args.n_per_dataset)
    aua_sample = rng.sample(aua_imgs, args.n_per_dataset)

    fig, axes = plt.subplots(2, args.n_per_dataset,
                             figsize=(3 * args.n_per_dataset, 6))
    for i, ip in enumerate(vis_sample):
        lp = vis_lbls / (ip.stem + ".txt")
        draw_one(axes[0, i], ip, lp, VISDRONE_CLASSES,
                 f"VisDrone — {ip.name}")
    for i, ip in enumerate(aua_sample):
        lp = aua_lbls / (ip.stem + ".txt")
        draw_one(axes[1, i], ip, lp, AUAIR_CLASSES,
                 f"AU-AIR — {ip.name}")

    fig.suptitle("Sanity check do conversor YOLO — bboxes sobrepostas nas imagens originais",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", dpi=150)
    print(f"[ok] {args.out}")
    print(f"     {args.n_per_dataset} imgs VisDrone + {args.n_per_dataset} imgs AU-AIR, seed={args.seed}")


if __name__ == "__main__":
    main()
