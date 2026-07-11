#!/usr/bin/env python3
"""Comparativo 3-via FedAvg/FedProx/SCAFFOLD em AU-AIR natural por voo (K=8)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FED = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/experiments/fed_yolo")
RUNS = FED / "runs/fl_runs"
OUT_APR = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/Apresentação/img/results/fl_3way_natbs.png")
OUT_QUALI = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/QualiMestradoPPGI_RicardoMiranda/fig/results/fl_3way_natbs.png")

CONFIGS = [
    ("FedAvg",                          "fedavg_natbs_K8",   "#1f77b4", "o"),
    ("FedProx ($\\mu{=}0{,}01$)",       "fedprox_natbs_K8",  "#2ca02c", "s"),
    ("SCAFFOLD",                        "scaffold_natbs_K8", "#d62728", "^"),
]
BASELINE_MAP = 0.365


def main():
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    rows = []
    for label, run, color, marker in CONFIGS:
        h = json.loads((RUNS / run / "history.json").read_text())
        rounds = [x["round"] for x in h]
        maps = [x["map50"] for x in h]
        peak = max(maps); peak_r = rounds[maps.index(peak)]
        final = maps[-1]
        drift = (final - peak) * 100
        rows.append((label, peak, peak_r, final, drift))
        ax.plot(rounds, maps, color=color, marker=marker, markersize=5,
                linewidth=1.9, alpha=0.92, label=label)
        ax.axvline(peak_r, color=color, linestyle=":", alpha=0.35, linewidth=1)

    ax.axhline(BASELINE_MAP, color="black", linestyle="--", linewidth=1.0,
               alpha=0.65, label=f"Centralizado (teto $={BASELINE_MAP:.3f}$)")
    ax.set_xlabel("Round de comunicação")
    ax.set_ylabel("mAP@$0{,}5$ no conjunto de validação global")
    ax.set_title("AU-AIR natural por voo ($K{=}8$, $R{=}10$, $E{=}15$): comparativo 3-via",
                 fontsize=11, fontweight="bold")
    ax.set_xlim(0.5, 10.5)
    ax.set_xticks(range(1, 11))
    ax.set_ylim(0.10, 0.40)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", fontsize=9, frameon=True, ncol=2)
    fig.tight_layout()
    for out in (OUT_APR, OUT_QUALI):
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"[ok] {out}")
    print()
    print(f"{'Algoritmo':<25} {'Pico':>7} {'r-pico':>7} {'Final':>7} {'Drift(pp)':>10}")
    for label, peak, pr, final, drift in rows:
        print(f"{label:<25} {peak:>7.4f} {pr:>7d} {final:>7.4f} {drift:>+10.2f}")


if __name__ == "__main__":
    main()
