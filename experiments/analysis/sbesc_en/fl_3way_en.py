#!/usr/bin/env python3
"""SBESC (English) 3-way convergence: FedAvg/FedProx/SCAFFOLD, two regimes.

Vector PDF + PNG. Reads the seed-0 histories used in the ENIAC submission
(paper_eniac/), plotting validation mAP@0.5 per round for the natural and
Dirichlet alpha=0.5 regimes side by side.

Output: <repo>/manuscripts/papers/sbesc2026/fig/fl_3way_crossregime.{pdf,png}
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[3]
RUNS = REPO / "experiments" / "fed_yolo" / "runs" / "fl_runs" / "paper_eniac"
FIG = REPO / "manuscripts" / "papers" / "sbesc2026" / "fig"

CONFIGS = [
    ("FedAvg", "fedavg", "#1f77b4", "o"),
    (r"FedProx ($\mu=0.01$)", "fedprox", "#2ca02c", "s"),
    ("SCAFFOLD", "scaffold", "#d62728", "^"),
]
REGIMES = [
    ("Natural (per-flight session)", "natbs_K8"),
    (r"Dirichlet $\alpha=0.5$", "dir05_K8"),
]
BASELINE_MAP = 0.365


def main():
    plt.rcParams.update({"font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, (title, suffix) in zip(axes, REGIMES):
        for label, algo, color, marker in CONFIGS:
            h = json.loads((RUNS / f"{algo}_{suffix}" / "history.json").read_text())
            rounds = [x["round"] for x in h]
            maps = [x["map50"] for x in h]
            ax.plot(rounds, maps, color=color, marker=marker, markersize=5,
                    linewidth=1.9, alpha=0.92, label=label)
        ax.axhline(BASELINE_MAP, color="black", linestyle="--", linewidth=1.0,
                   alpha=0.6,
                   label=f"Centralized ceiling ($={BASELINE_MAP:.3f}$)"
                   if title.startswith("Natural") else None)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Communication round")
        ax.set_xlim(0.5, 10.5)
        ax.set_xticks(range(1, 11))
        ax.set_ylim(0.10, 0.40)
        ax.grid(True, linestyle=":", alpha=0.4)
    axes[0].set_ylabel("Validation mAP@0.5")
    axes[0].legend(loc="lower right", fontsize=9, frameon=True)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = FIG / f"fl_3way_crossregime.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        print(f"[ok] {p}")


if __name__ == "__main__":
    main()
