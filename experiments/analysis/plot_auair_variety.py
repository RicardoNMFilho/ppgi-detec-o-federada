#!/usr/bin/env python3
"""Composite figure: variety of viewpoints and altitudes across AU-AIR sessions.

Picks one object-rich frame per flight session (8 sessions), labels each with
its altitude and camera pitch, and lays them out in a grid sorted by altitude.
Shows that each session carries its own viewpoint/scale -- the source of the
inter-session feature-skew.

Usage:
    python plot_auair_variety.py --out <dir>
"""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "data" / "auair"
IMAGES = DATA / "images"
TELEM = DATA / "frame_telemetry.csv"
MIN_BOXES = 8


def load_rows():
    rows = []
    with TELEM.open() as f:
        for r in csv.DictReader(f):
            m = re.match(r"frame_(\d{14})_", r["image_name"])
            if not m:
                continue
            try:
                rows.append({
                    "name": r["image_name"],
                    "session": m.group(1),
                    "alt": float(r["altitude_m"]),
                    "pitch": float(r.get("angle_theta", "nan") or "nan"),
                    "nb": int(float(r.get("n_boxes", 0) or 0)),
                })
            except ValueError:
                continue
    return rows


def pick_per_session(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["session"]].append(r)
    picks = []
    for s in sorted(by):
        cand = [r for r in by[s] if r["nb"] >= MIN_BOXES
                and (IMAGES / r["name"]).exists()]
        if not cand:
            cand = [r for r in by[s] if (IMAGES / r["name"]).exists()]
        if not cand:
            continue
        # richest frame (most boxes) as the session's representative
        picks.append(max(cand, key=lambda r: r["nb"]))
    return sorted(picks, key=lambda r: r["alt"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "cache"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    picks = pick_per_session(load_rows())
    print(f"{len(picks)} sessions")
    n = len(picks)
    cols = 4
    rows_n = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(13, 3.4 * rows_n))
    axes = axes.ravel()
    for i, (ax, r) in enumerate(zip(axes, picks)):
        img = Image.open(IMAGES / r["name"]).convert("RGB")
        img.thumbnail((640, 640))
        ax.imshow(img)
        ax.set_title(f"Session S{i + 1}  —  altitude {r['alt']:.0f} m",
                     fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        print(f"  S{i+1} {r['name']} alt={r['alt']:.0f} nb={r['nb']}")
    for ax in axes[n:]:
        ax.axis("off")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = out / f"auair_variety.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
