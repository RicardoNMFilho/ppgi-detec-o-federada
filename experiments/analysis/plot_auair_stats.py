#!/usr/bin/env python3
"""Quantitative descriptors of the AU-AIR dataset for the SBESC paper/slides.

Three panels (English labels):
  (a) instances per class (log-scale bar) -- shows heavy class imbalance;
  (b) object size distribution (sqrt of normalized bbox area) -- shows the
      small-object regime;
  (c) frames per flight session (natural K=8 partition) -- shows quantity skew.

Reads the YOLO labels and the natural-partition client lists directly.
Outputs auair_stats.png (and per-panel data printed to stdout).

Usage:
    python plot_auair_stats.py --out <dir>
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

CLASSES = ["Human", "Car", "Truck", "Van", "Motorbike", "Bicycle", "Bus", "Trailer"]
DATA = Path(__file__).resolve().parents[1] / "data" / "auair"
LABELS = DATA / "labels"
NATURAL = DATA / "partitions" / "natural_bysession_K8"

BLUE, ORANGE, GREEN = "#2c7fb8", "#de5825", "#3cb371"


def collect_boxes():
    """Return (class_counts over all labels, array of sqrt(area) per box)."""
    counts = Counter()
    sizes = []
    for txt in LABELS.glob("*.txt"):
        for line in txt.read_text().splitlines():
            p = line.split()
            if len(p) != 5:
                continue
            c = int(p[0])
            w, h = float(p[3]), float(p[4])
            counts[c] += 1
            sizes.append(np.sqrt(max(w * h, 0.0)))
    return counts, np.asarray(sizes)


def frames_per_session():
    sizes = []
    for k in range(8):
        f = NATURAL / f"client_{k}" / "train.txt"
        n = sum(1 for _ in f.open()) if f.exists() else 0
        sizes.append(n)
    return sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "cache"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    counts, sizes = collect_boxes()
    sess = frames_per_session()

    total = int(sum(counts.values()))
    car_pct = 100.0 * counts.get(1, 0) / total
    med_size = 100.0 * float(np.median(sizes))  # % of image linear dim
    print(f"total instances: {total}")
    print(f"Car share: {car_pct:.1f}%")
    print(f"median object size (sqrt-area, % of image): {med_size:.2f}")
    print(f"frames/session: min {min(sess)} max {max(sess)} "
          f"(factor {max(sess)/max(min(sess),1):.1f}x)")

    plt.rcParams.update({"font.size": 11, "axes.grid": True,
                         "grid.alpha": 0.3, "axes.axisbelow": True})
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))

    # (a) instances per class, log scale
    vals = [counts.get(i, 0) for i in range(8)]
    order = np.argsort(vals)[::-1]
    ax[0].bar([CLASSES[i] for i in order], [vals[i] for i in order],
              color=BLUE, edgecolor="black", linewidth=0.4)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("Instances (log)")
    ax[0].set_title(f"(a) Class distribution\n{total:,} boxes, "
                    f"Car = {car_pct:.0f}%")
    ax[0].tick_params(axis="x", rotation=55)
    for lbl in ax[0].get_xticklabels():
        lbl.set_ha("right")

    # (b) object size histogram
    ax[1].hist(100.0 * sizes, bins=60, range=(0, 25),
               color=ORANGE, edgecolor="black", linewidth=0.3)
    ax[1].axvline(med_size, color="black", ls="--", lw=1.2,
                  label=f"median {med_size:.1f}%")
    ax[1].set_xlabel(r"Object size: $\sqrt{w\cdot h}$ (% of image)")
    ax[1].set_ylabel("Boxes")
    ax[1].set_title("(b) Object size\nsmall-object regime")
    ax[1].legend(fontsize=9)

    # (c) frames per flight session
    ax[2].bar([f"S{k}" for k in range(8)], sess,
              color=GREEN, edgecolor="black", linewidth=0.4)
    ax[2].set_ylabel("Train frames")
    ax[2].set_title(f"(c) Frames per flight session\n"
                    f"{min(sess)}--{max(sess)} "
                    f"({max(sess)/max(min(sess),1):.0f}x, quantity-skew)")
    ax[2].tick_params(axis="x", rotation=0)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = out / f"auair_stats.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
