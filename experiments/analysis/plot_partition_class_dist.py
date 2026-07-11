#!/usr/bin/env python3
"""Comparativo per-cliente da distribuição de classes:
   Natural (por sessão de voo) vs Dirichlet (alpha=0.5).

Saída: barras empilhadas por cliente, painéis lado a lado.
"""
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_ROOT = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/experiments")
PARTITIONS_DIR = EXP_ROOT / "data/auair/partitions"
LABELS_DIR = Path("/data/ricardo.filho/datasets/auair/labels")
OUT_APR = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/Apresentação/img/results/auair_partition_class_dist.png")
OUT_PAPER = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/Paper-ENIAC2026/fig/auair_partition_class_dist.png")
OUT_QUALI = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/QualiMestradoPPGI_RicardoMiranda/fig/results/auair_partition_class_dist.png")

CLASSES = ["human", "car", "truck", "van", "motorbike", "bicycle", "bus", "trailer"]
PARTITIONS = [
    ("Natural por sessão de voo", PARTITIONS_DIR / "natural_bysession_K8"),
    ("Dirichlet $\\alpha = 0{,}5$", PARTITIONS_DIR / "dirichlet_alpha0.5_K8_s0"),
]

CMAP = plt.get_cmap("tab10")
COLORS = [CMAP(i) for i in range(len(CLASSES))]


def class_counts_per_client(partition_dir):
    """Return matrix [K, C] of fraction of boxes per class per client."""
    clients = sorted([p for p in partition_dir.iterdir() if p.is_dir() and p.name.startswith("client_")])
    K = len(clients)
    C = len(CLASSES)
    counts = np.zeros((K, C), dtype=float)
    for k, cdir in enumerate(clients):
        train_txt = cdir / "train.txt"
        for img_line in train_txt.read_text().splitlines():
            img_path = Path(img_line.strip())
            lbl_path = LABELS_DIR / (img_path.stem + ".txt")
            if not lbl_path.exists():
                continue
            for line in lbl_path.read_text().splitlines():
                if not line.strip():
                    continue
                cls = int(line.split()[0])
                counts[k, cls] += 1
    row_sum = counts.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1
    return counts / row_sum * 100.0  # percentages


def main():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for ax, (title, pdir) in zip(axes, PARTITIONS):
        mat = class_counts_per_client(pdir)
        K = mat.shape[0]
        x = np.arange(K)
        bottom = np.zeros(K)
        for c in range(len(CLASSES)):
            ax.bar(x, mat[:, c], bottom=bottom, color=COLORS[c],
                   edgecolor="white", linewidth=0.4, label=CLASSES[c])
            bottom += mat[:, c]
        ax.set_xticks(x)
        ax.set_xticklabels([f"$k_{{{i}}}$" for i in range(K)])
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Cliente")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", linestyle=":", alpha=0.4)
    axes[0].set_ylabel("Distribuição de classes (\\%)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9,
                   frameon=True, title="Classe")
    fig.tight_layout()
    for out in (OUT_APR, OUT_PAPER, OUT_QUALI):
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"[ok] {out}")


if __name__ == "__main__":
    main()
