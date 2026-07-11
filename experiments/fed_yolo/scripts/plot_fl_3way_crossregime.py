#!/usr/bin/env python3
"""Comparativo cross-regime: 2 painéis lado a lado mostrando
FedAvg/FedProx/SCAFFOLD em (i) natural por voo e (ii) Dirichlet alpha=0.5.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FED = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/experiments/fed_yolo")
RUNS = FED / "runs/fl_runs"
OUT_PAPER = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/Paper-ENIAC2026/fig/fl_3way_crossregime.png")
OUT_APR = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/Apresentação/img/results/fl_3way_crossregime.png")
OUT_QUALI = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/QualiMestradoPPGI_RicardoMiranda/fig/results/fl_3way_crossregime.png")

CONFIGS = [
    ("FedAvg",                    "fedavg",   "#1f77b4", "o"),
    ("FedProx ($\\mu{=}0{,}01$)", "fedprox",  "#2ca02c", "s"),
    ("SCAFFOLD",                  "scaffold", "#d62728", "^"),
]
REGIMES = [
    ("Natural por sessão de voo", "natbs_K8"),
    ("Dirichlet $\\alpha = 0{,}5$", "dir05_K8"),
]
BASELINE_MAP = 0.365


def main():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, (title, suffix) in zip(axes, REGIMES):
        for label, algo, color, marker in CONFIGS:
            run = f"{algo}_{suffix}"
            h = json.loads((RUNS / run / "history.json").read_text())
            rounds = [x["round"] for x in h]
            maps = [x["map50"] for x in h]
            peak = max(maps); peak_r = rounds[maps.index(peak)]
            ax.plot(rounds, maps, color=color, marker=marker, markersize=5,
                    linewidth=1.9, alpha=0.92, label=label)
            ax.axvline(peak_r, color=color, linestyle=":", alpha=0.30, linewidth=1)
        ax.axhline(BASELINE_MAP, color="black", linestyle="--", linewidth=1.0,
                   alpha=0.6, label=f"Teto centralizado ($={BASELINE_MAP:.3f}$)" if title.startswith("Natural") else None)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Round de comunicação")
        ax.set_xlim(0.5, 10.5)
        ax.set_xticks(range(1, 11))
        ax.set_ylim(0.10, 0.40)
        ax.grid(True, linestyle=":", alpha=0.4)
    axes[0].set_ylabel("mAP@$0{,}5$ no conjunto de validação")
    axes[0].legend(loc="lower right", fontsize=9, frameon=True)
    fig.tight_layout()
    for out in (OUT_PAPER, OUT_APR, OUT_QUALI):
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"[ok] {out}")


if __name__ == "__main__":
    main()
