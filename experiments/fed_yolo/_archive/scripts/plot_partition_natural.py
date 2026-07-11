#!/usr/bin/env python3
"""Plota uma partição 'natural' (formato natural.py) em 2 painéis:
  superior: stacked bars cliente × classe dominante (label skew)
  inferior: stacked bars cliente × resolução     (feature/quality skew)

Uso:
    python plot_partition_natural.py partition.json [--out fig.png]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("partition_json", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    data = json.loads(args.partition_json.read_text())
    cfg = data["config"]
    stats = data["stats"]
    n_clients = cfg["n_clients"]
    n_classes = cfg["n_classes"]
    strategy = cfg.get("strategy", "?")

    # classes
    class_mat = np.zeros((n_classes, n_clients), dtype=int)
    for k_str, s in stats.items():
        k = int(k_str)
        for c_str, n in s.get("class_counts", {}).items():
            class_mat[int(c_str), k] = n

    # resoluções: detecta todas as resoluções únicas no dataset
    all_res = sorted({r for s in stats.values() for r in s.get("resolutions", {})})
    res_mat = np.zeros((len(all_res), n_clients), dtype=int)
    for k_str, s in stats.items():
        k = int(k_str)
        for r, n in s.get("resolutions", {}).items():
            res_mat[all_res.index(r), k] = n

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    x = np.arange(n_clients)
    xlabels = [f"k{i}" for i in range(n_clients)]

    # painel 1: classes
    cmap1 = plt.get_cmap("tab10")
    bottom = np.zeros(n_clients)
    for c in range(n_classes):
        label = VISDRONE_CLASSES[c] if c < len(VISDRONE_CLASSES) else f"C{c}"
        ax1.bar(x, class_mat[c], bottom=bottom, color=cmap1(c), label=label,
                width=0.78, edgecolor="white", linewidth=0.4)
        bottom += class_mat[c]
    ax1.set_ylabel("Imagens (classe dominante)")
    ax1.set_title(f"Partição natural por sequência — estratégia: {strategy} | "
                  f"VisDrone-DET, {n_clients} clientes")
    ax1.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7,
               frameon=False, title="classe")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.4)

    # painel 2: resoluções
    cmap2 = plt.get_cmap("Set2")
    bottom = np.zeros(n_clients)
    for i, r in enumerate(all_res):
        ax2.bar(x, res_mat[i], bottom=bottom, color=cmap2(i % 8), label=r,
                width=0.78, edgecolor="white", linewidth=0.4)
        bottom += res_mat[i]
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels)
    ax2.set_xlabel("Cliente")
    ax2.set_ylabel("Imagens (resolução)")
    ax2.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7,
               frameon=False, title="resolução")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4)

    fig.tight_layout()
    out = args.out or args.partition_json.with_suffix(".png")
    fig.savefig(out, bbox_inches="tight", dpi=150)
    print(f"[ok] {out}")


if __name__ == "__main__":
    main()
