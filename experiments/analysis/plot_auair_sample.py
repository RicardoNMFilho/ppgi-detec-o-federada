#!/usr/bin/env python3
"""Renderiza um frame de exemplo do AU-AIR com as bounding boxes
sobrepostas, para uso como figura ilustrativa do dataset."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

IMG_DIR = Path("/data/ricardo.filho/datasets/auair/images")
LBL_DIR = Path("/data/ricardo.filho/datasets/auair/labels")

OUT_APR = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/Apresentação/img/results/auair_sample.png")
OUT_PAPER = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/Paper-ENIAC2026/fig/auair_sample.png")
OUT_QUALI = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/QualiMestradoPPGI_RicardoMiranda/fig/results/auair_sample.png")

# Frame escolhido por ter múltiplas classes visíveis (humano + carro + caminhão)
CANDIDATES = [
    "frame_20190829091111_x_0001500.jpg",
    "frame_20190829091111_x_0002000.jpg",
    "frame_20190829091111_x_0002500.jpg",
    "frame_20190829091111_x_0003000.jpg",
    "frame_20190829091111_x_0003500.jpg",
    "frame_20190829091111_x_0004000.jpg",
]

CLASSES = ["human", "car", "truck", "van", "motorbike", "bicycle", "bus", "trailer"]
CMAP = plt.get_cmap("tab10")
COLORS = [CMAP(i) for i in range(len(CLASSES))]


def pick_frame():
    """Escolhe um frame com pelo menos 2 classes diferentes e >= 5 boxes."""
    best = None
    best_diversity = 0
    for name in CANDIDATES:
        lp = LBL_DIR / (Path(name).stem + ".txt")
        if not lp.exists():
            continue
        cls_set = set()
        n = 0
        for line in lp.read_text().splitlines():
            if not line.strip():
                continue
            cls_set.add(int(line.split()[0]))
            n += 1
        diversity = len(cls_set) * 10 + n
        if diversity > best_diversity and n >= 5:
            best_diversity = diversity
            best = name
    return best or CANDIDATES[0]


def main():
    frame = pick_frame()
    print(f"[info] frame escolhido: {frame}")
    img_path = IMG_DIR / frame
    lbl_path = LBL_DIR / (Path(frame).stem + ".txt")

    img = Image.open(img_path)
    W, H = img.size

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.imshow(img)
    classes_present = set()
    for line in lbl_path.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split()
        cls = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = (cx - bw / 2) * W
        y1 = (cy - bh / 2) * H
        rect = mpatches.Rectangle((x1, y1), bw * W, bh * H,
                                   linewidth=1.8, edgecolor=COLORS[cls],
                                   facecolor="none")
        ax.add_patch(rect)
        ax.text(x1, y1 - 4, CLASSES[cls], fontsize=8, color="white",
                bbox=dict(facecolor=COLORS[cls], edgecolor="none", pad=1.5,
                          alpha=0.85))
        classes_present.add(cls)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    handles = [mpatches.Patch(color=COLORS[c], label=CLASSES[c])
               for c in sorted(classes_present)]
    ax.legend(handles=handles, loc="lower right", fontsize=8, ncol=2,
              framealpha=0.9)
    fig.tight_layout()
    for out in (OUT_APR, OUT_PAPER, OUT_QUALI):
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"[ok] {out}")


if __name__ == "__main__":
    main()
