#!/usr/bin/env python3
"""Sobrepõe as curvas de mAP@0.5 das 3 corridas FL (FedAvg/FedProx/SCAFFOLD)
sobre AU-AIR Dir(0.5), K=5, 50 rounds.

Uso:
  python scripts/plot_fl_3way_compare.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FED = Path("/home/ricardo/Documents/ppgi/Experimentos/fed_yolo")
RUNS = FED / "runs/fl_runs"
OUT = FED / "runs/fl_runs/_aggregated/fl_3way_compare.png"

CONFIGS = [
    ("FedAvg",   "fedavg_dir05_s0",   "#1f77b4", "o"),
    ("FedProx ($\\mu{=}0{,}01$)", "fedprox_dir05_s0", "#2ca02c", "s"),
    ("SCAFFOLD", "scaffold_dir05_s0", "#d62728", "^"),
]

BASELINE_MAP = 0.365  # YOLOv8n centralizado, 50 ep early-stop r49


def main():
    fig, ax = plt.subplots(figsize=(8.5, 4.6))

    summary_rows = []
    for label, run, color, marker in CONFIGS:
        h = json.loads((RUNS / run / "history.json").read_text())
        rounds = [x["round"] for x in h]
        maps = [x["map50"] for x in h]
        peak = max(maps)
        peak_r = rounds[maps.index(peak)]
        final = maps[-1]
        last10 = maps[-10:]
        mean_last10 = sum(last10) / len(last10)
        drift = (final - peak) * 100
        summary_rows.append((label, peak, peak_r, final, mean_last10, drift))

        ax.plot(rounds, maps, color=color, marker=marker, markersize=4,
                linewidth=1.7, alpha=0.92, label=label)
        # marcador de pico
        ax.axvline(peak_r, color=color, linestyle=":", alpha=0.35, linewidth=1)

    # teto centralizado
    ax.axhline(BASELINE_MAP, color="black", linestyle="--", linewidth=1.0,
               alpha=0.65,
               label=f"Centralizado (teto = {BASELINE_MAP:.3f})")

    ax.set_xlabel("Round de comunicação")
    ax.set_ylabel("mAP@$0{,}5$ no conjunto de teste global")
    ax.set_title("AU-AIR Dir($\\alpha{=}0{,}5$), $K{=}5$ — 3 algoritmos federados",
                 fontsize=11, fontweight="bold")
    ax.set_xlim(0, 51)
    ax.set_ylim(0.15, 0.40)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", fontsize=9, frameon=True, ncol=2)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print(f"[ok] {OUT}")
    print()
    print(f"{'Algoritmo':<22} {'Pico':>7} {'r-pico':>7} {'Final':>7} "
          f"{'Méd.10':>7} {'Drift(pp)':>10}")
    for r in summary_rows:
        label, peak, pr, final, m10, drift = r
        print(f"{label:<22} {peak:>7.4f} {pr:>7d} {final:>7.4f} "
              f"{m10:>7.4f} {drift:>+10.2f}")


if __name__ == "__main__":
    main()
