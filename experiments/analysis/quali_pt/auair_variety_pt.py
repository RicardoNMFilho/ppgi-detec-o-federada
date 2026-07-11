#!/usr/bin/env python3
"""Variedade de visadas/altitudes do AU-AIR (pt-BR) — uma sessão por painel.

Saída (PDF+PNG): manuscripts/dissertation/fig/auair_variety.{pdf,png}
"""
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "experiments" / "data" / "auair"
IMAGES = DATA / "images"
TELEM = DATA / "frame_telemetry.csv"
FIG = REPO / "manuscripts" / "dissertation" / "fig"
MIN_BOXES = 8


def load_rows():
    rows = []
    with TELEM.open() as f:
        for r in csv.DictReader(f):
            m = re.match(r"frame_(\d{14})_", r["image_name"])
            if not m:
                continue
            try:
                rows.append({"name": r["image_name"], "session": m.group(1),
                             "alt": float(r["altitude_m"]),
                             "nb": int(float(r.get("n_boxes", 0) or 0))})
            except ValueError:
                continue
    return rows


def main():
    by = defaultdict(list)
    for r in load_rows():
        by[r["session"]].append(r)
    picks = []
    for s in sorted(by):
        cand = [r for r in by[s] if r["nb"] >= MIN_BOXES and (IMAGES / r["name"]).exists()] \
               or [r for r in by[s] if (IMAGES / r["name"]).exists()]
        if cand:
            picks.append(max(cand, key=lambda r: r["nb"]))
    picks.sort(key=lambda r: r["alt"])

    cols = 4
    rows_n = (len(picks) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(13, 3.4 * rows_n))
    axes = axes.ravel()
    for i, (ax, r) in enumerate(zip(axes, picks)):
        img = Image.open(IMAGES / r["name"]).convert("RGB")
        img.thumbnail((640, 640))
        ax.imshow(img)
        ax.set_title(f"Sessão S{i+1}  —  altitude {r['alt']:.0f} m", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes[len(picks):]:
        ax.axis("off")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = FIG / f"auair_variety.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        print(f"[ok] {p}")


if __name__ == "__main__":
    main()
