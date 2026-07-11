#!/usr/bin/env python3
"""Gera histograma stacked-bar (cliente x classe) a partir de uma partição JSON.

Uso:
    python plot_partition.py partition.json [--out partition.png]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VISDRONE_CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]
AUAIR_CLASSES = [
    "Human", "Car", "Truck", "Van", "Motorbike", "Bicycle", "Bus", "Trailer",
]
CLASS_SETS = {"visdrone": VISDRONE_CLASSES, "auair": AUAIR_CLASSES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("partition_json", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--classes", choices=list(CLASS_SETS), default="visdrone")
    args = ap.parse_args()

    data = json.loads(args.partition_json.read_text())
    stats = data["stats"]
    cfg = data["config"]
    n_clients = cfg["n_clients"]
    n_classes = cfg["n_classes"]
    alpha = cfg["alpha"]

    # matriz [classe][cliente]
    matrix = np.zeros((n_classes, n_clients), dtype=int)
    for k_str, c_counts in stats.items():
        k = int(k_str)
        for c_str, n in c_counts.items():
            matrix[int(c_str), k] = n

    fig, ax = plt.subplots(figsize=(9, 5))
    cmap = plt.get_cmap("tab10")
    bottom = np.zeros(n_clients)
    x = np.arange(n_clients)
    class_names = CLASS_SETS[args.classes]
    for c in range(n_classes):
        label = class_names[c] if c < len(class_names) else f"C{c}"
        ax.bar(x, matrix[c], bottom=bottom, color=cmap(c),
               label=label, width=0.78, edgecolor="white", linewidth=0.4)
        bottom += matrix[c]

    ax.set_xticks(x)
    ax.set_xticklabels([f"k{i}" for i in range(n_clients)])
    ax.set_xlabel("Cliente")
    ax.set_ylabel("Nº de imagens (por classe dominante)")
    ax.set_title(f"Particionamento Dirichlet $\\alpha={alpha}$ — VisDrone-DET, "
                 f"{n_clients} clientes")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
              fontsize=8, frameon=False)
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()

    out = args.out or args.partition_json.with_suffix(".png")
    fig.savefig(out, bbox_inches="tight", dpi=150)
    print(f"[ok] {out}")


if __name__ == "__main__":
    main()
