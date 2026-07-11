#!/usr/bin/env python3
"""Composite figure: variety of VisDrone-DET viewpoints/scenes with GT boxes.

Picks object-rich frames from distinct flight sequences (each sequence = a
different city/viewpoint), draws the ground-truth boxes, and lays them in a
grid. Complements the AU-AIR figures: VisDrone is near-nadir, denser and more
varied than AU-AIR's low-altitude oblique traffic.

Usage:
    python plot_visdrone_variety.py --out <dir> [--n 6]
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

VD = Path("/home/ricardo.filho/home/datasets/visdrone/task1/VisDrone2019-DET-val")
IMAGES, ANNOTS = VD / "images", VD / "annotations"

# VisDrone categories 1..10 -> color (0/11 = ignored/others, skipped)
CAT_COLOR = {
    1: "#e6194b", 2: "#f58231", 3: "#ffe119", 4: "#3cb44b", 5: "#42d4f4",
    6: "#4363d8", 7: "#911eb4", 8: "#f032e6", 9: "#bfef45", 10: "#fabed4",
}
CAT_PT = {
    1: "Pedestre", 2: "Pessoas", 3: "Bicicleta", 4: "Carro", 5: "Van",
    6: "Caminhão", 7: "Triciclo", 8: "Tric.-toldo", 9: "Ônibus",
    10: "Motocicleta",
}
SEQ_RE = re.compile(r"^(\d+)_")


def boxes(stem):
    out = []
    for line in (ANNOTS / f"{stem}.txt").read_text().splitlines():
        p = line.split(",")
        if len(p) < 6:
            continue
        x, y, w, h, score, cat = (int(p[0]), int(p[1]), int(p[2]),
                                  int(p[3]), int(p[4]), int(p[5]))
        if score == 0 or cat not in CAT_COLOR:
            continue
        out.append((x, y, w, h, cat))
    return out


def pick(n):
    """One object-rich frame per sequence, take the n densest sequences."""
    by_seq = defaultdict(list)
    for img in IMAGES.glob("*.jpg"):
        m = SEQ_RE.match(img.name)
        if m:
            by_seq[m.group(1)].append(img.stem)
    best = []
    for seq, stems in by_seq.items():
        cand = stems[len(stems) // 2]  # mid frame (deterministic)
        best.append((cand, len(boxes(cand))))
    best.sort(key=lambda t: t[1], reverse=True)
    # spread across the ranking so scenes differ, not all the same city
    step = max(1, len(best) // n)
    return [best[i][0] for i in range(0, len(best), step)][:n]


def draw(stem):
    im = Image.open(IMAGES / f"{stem}.jpg").convert("RGB")
    d = ImageDraw.Draw(im)
    bx = boxes(stem)
    lw = max(2, im.width // 500)
    for x, y, w, h, cat in bx:
        d.rectangle([x, y, x + w, y + h], outline=CAT_COLOR[cat], width=lw)
    return im, len(bx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "cache"))
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    stems = pick(args.n)
    cols = 3
    rows = (len(stems) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.0 * rows))
    axes = axes.ravel()
    for ax, stem in zip(axes, stems):
        im, nb = draw(stem)
        im.thumbnail((900, 900))
        ax.imshow(im)
        seq = SEQ_RE.match(stem).group(1)
        ax.set_title(f"Sequência {seq} — {nb} objetos", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        print(f"  seq {seq} {stem} objetos={nb}")
    for ax in axes[len(stems):]:
        ax.axis("off")
    handles = [plt.Line2D([0], [0], marker="s", linestyle="", markersize=8,
                          markerfacecolor="white", markeredgecolor=CAT_COLOR[c],
                          markeredgewidth=2, label=CAT_PT[c])
               for c in sorted(CAT_PT)]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("pdf", "png"):
        p = out / f"visdrone_variety.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
