#!/usr/bin/env python3
"""Plota partição AU-AIR por altitude em 2 painéis:
  superior: stacked bars cliente x classe (label skew induzido)
  inferior: faixa de altitude por cliente (feature/quality skew direto)

Uso:
    python plot_auair_altitude.py partition.json [--out fig.png]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AUAIR_CLASSES = ["Human", "Car", "Truck", "Van", "Motorbike", "Bicycle", "Bus", "Trailer"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("partition_json", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    data = json.loads(args.partition_json.read_text())
    cfg = data["config"]
    stats = data["stats"]
    n_clients = cfg["n_clients"]
    strategy = cfg["strategy"]
    n_classes = cfg["n_classes"]

    # matriz [classe][cliente]
    class_mat = np.zeros((n_classes, n_clients), dtype=int)
    sizes = []
    edges = []
    for k_str, s in stats.items():
        k = int(k_str)
        for c_str, n in s.get("class_counts", {}).items():
            class_mat[int(c_str), k] = n
        sizes.append(s["n_images"])
        edges.append((s["altitude_min_m"], s["altitude_max_m"], s["altitude_mean_m"]))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7),
                                    gridspec_kw={"height_ratios": [3, 1.5]})
    x = np.arange(n_clients)
    xlabels = [f"k{i}\n({e[0]:.1f}–{e[1]:.1f}m)" for i, e in enumerate(edges)]

    # painel 1: classes
    cmap = plt.get_cmap("tab10")
    bottom = np.zeros(n_clients)
    for c in range(n_classes):
        label = AUAIR_CLASSES[c] if c < len(AUAIR_CLASSES) else f"C{c}"
        ax1.bar(x, class_mat[c], bottom=bottom, color=cmap(c), label=label,
                width=0.78, edgecolor="white", linewidth=0.4)
        bottom += class_mat[c]
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=8)
    ax1.set_ylabel("Boxes (por classe)", fontsize=9)
    ax1.set_title(
        f"Partição AU-AIR por altitude real — estratégia: {strategy} "
        f"({n_clients} clientes, {sum(sizes)} frames)",
        fontsize=10, fontweight="bold")
    ax1.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
               fontsize=8, frameon=False, title="classe")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.4)

    # painel 2: faixas de altitude (segmento horizontal por cliente)
    for k, (lo, hi, m) in enumerate(edges):
        ax2.barh(k, hi - lo, left=lo, height=0.7,
                 color=plt.get_cmap("plasma")(k / max(n_clients - 1, 1)),
                 edgecolor="black", linewidth=0.5)
        ax2.text(m, k, f"{sizes[k]} frames", ha="center", va="center",
                 fontsize=8, color="white", fontweight="bold")
    ax2.set_yticks(range(n_clients))
    ax2.set_yticklabels([f"k{i}" for i in range(n_clients)])
    ax2.set_xlabel("Altitude (m, telemetria do drone)", fontsize=9)
    ax2.set_ylabel("Cliente", fontsize=9)
    ax2.grid(True, axis="x", linestyle=":", alpha=0.4)
    ax2.set_xlim(0, max(e[1] for e in edges) * 1.05)
    ax2.invert_yaxis()  # k0 no topo

    fig.tight_layout()
    out = args.out or args.partition_json.with_suffix(".png")
    fig.savefig(out, bbox_inches="tight", dpi=150)
    print(f"[ok] {out}")


if __name__ == "__main__":
    main()
