#!/usr/bin/env python3
"""SBESC (English) final-mAP bar chart: algorithm x regime, mean +/- std.

Vector PDF + PNG. Values are the end-of-training aggregates over 3 seeds
(Table II of the paper). Shows the ordering flip: SCAFFOLD wins natural,
FedProx/FedAvg lead Dirichlet, SCAFFOLD degrades at alpha=0.3.

Output: <repo>/manuscripts/papers/sbesc2026/fig/map_by_regime.{pdf,png}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
FIG = REPO / "manuscripts" / "papers" / "sbesc2026" / "fig"

REGIMES = ["Natural\n(per-flight)", r"Dirichlet $\alpha=0.5$",
           r"Dirichlet $\alpha=0.3$"]
ALGOS = [
    ("FedAvg", "#1f77b4", [0.255, 0.320, 0.323], [0.002, 0.001, 0.005]),
    ("FedProx", "#2ca02c", [0.254, 0.323, 0.323], [0.002, 0.003, 0.005]),
    ("SCAFFOLD", "#d62728", [0.277, 0.317, 0.281], [0.003, 0.006, 0.035]),
]
BASELINE_MAP = 0.365


def main():
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(REGIMES))
    w = 0.26
    for i, (name, color, means, stds) in enumerate(ALGOS):
        ax.bar(x + (i - 1) * w, means, w, yerr=stds, capsize=3, label=name,
               color=color, edgecolor="black", linewidth=0.5,
               error_kw={"elinewidth": 1.0, "ecolor": "#333"})
    ax.axhline(BASELINE_MAP, color="black", linestyle="--", linewidth=1.1,
               alpha=0.7, label=f"Centralized ceiling ({BASELINE_MAP:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(REGIMES)
    ax.set_ylabel("Final mAP@0.5")
    ax.set_ylim(0.0, 0.40)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower center", ncol=2, fontsize=9, frameon=True)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = FIG / f"map_by_regime.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        print(f"[ok] {p}")


if __name__ == "__main__":
    main()
