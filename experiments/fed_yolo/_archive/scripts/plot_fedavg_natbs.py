#!/usr/bin/env python3
"""Curva FedAvg sob AU-AIR natural por sessão de voo (K=8, R=10, E=15)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FED = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/experiments/fed_yolo")
RUN = FED / "runs/fl_runs/fedavg_natbs_K8"
OUT_APR = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/Apresentação/img/results/fedavg_natbs_K8_curve.png")

BASELINE_MAP = 0.365


def main():
    h = json.loads((RUN / "history.json").read_text())
    rounds = [x["round"] for x in h]
    maps = [x["map50"] for x in h]
    map95 = [x["map5095"] for x in h]

    peak = max(maps)
    peak_r = rounds[maps.index(peak)]
    final = maps[-1]
    last5 = maps[-5:]
    mean_last5 = sum(last5) / len(last5)

    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.plot(rounds, maps, color="#1f77b4", marker="o", markersize=5,
            linewidth=1.9, label="mAP@$0{,}5$")
    ax.plot(rounds, map95, color="#7f7f7f", marker="s", markersize=4,
            linewidth=1.4, alpha=0.8, label="mAP@$0{,}5{:}0{,}95$")
    ax.axhline(BASELINE_MAP, color="black", linestyle="--", linewidth=1.0,
               alpha=0.7, label=f"Centralizado (teto $={BASELINE_MAP:.3f}$)")
    ax.axvline(peak_r, color="#1f77b4", linestyle=":", alpha=0.45,
               linewidth=1.1)
    ax.annotate(f"pico r{peak_r}: {peak:.4f}",
                xy=(peak_r, peak), xytext=(peak_r - 2.4, peak + 0.022),
                fontsize=9, color="#1f77b4",
                arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.9))

    ax.set_xlabel("Round de comunicação")
    ax.set_ylabel("mAP no conjunto de validação global")
    ax.set_title("FedAvg + YOLOv8n — AU-AIR natural por voo ($K{=}8$, $R{=}10$, $E{=}15$)",
                 fontsize=10.5, fontweight="bold")
    ax.set_xlim(0.5, 10.5)
    ax.set_xticks(rounds)
    ax.set_ylim(0.0, 0.42)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", fontsize=9, frameon=True)

    fig.tight_layout()
    OUT_APR.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_APR, dpi=150, bbox_inches="tight")
    print(f"[ok] {OUT_APR}")
    print(f"  pico r{peak_r}: {peak:.4f}  final r{rounds[-1]}: {final:.4f}  "
          f"media ultimas 5: {mean_last5:.4f}  vs teto: {peak/BASELINE_MAP*100:.1f}%")


if __name__ == "__main__":
    main()
