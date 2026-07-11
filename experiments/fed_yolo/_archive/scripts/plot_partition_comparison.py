#!/usr/bin/env python3
"""Gera figura comparativa Dirichlet × Natural com métricas quantitativas.

3 painéis lado a lado:
  - Label KL avg     (Dirichlet domina)
  - Feature KL avg   (Natural / altitude domina)
  - Quantity CoV     (Dirichlet desbalanceia, balanced zera)

Cada barra = 1 partição; cores agrupam por família (Dirichlet × Natural × Altitude).

Uso:
    python plot_partition_comparison.py visdrone_metrics.csv --out fig.png
    python plot_partition_comparison.py auair_metrics.csv --out fig.png
"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def family_of(name):
    n = name.lower()
    if "dirichlet" in n or re.search(r"alpha\d", n):
        return "Dirichlet"
    if "altitude" in n:
        return "Altitude (telemetria)"
    if "natural" in n:
        return "Natural (sequência/sessão)"
    return "outro"


def label_of(name):
    """Encurta o nome da partição."""
    n = name.replace("partition_", "").replace("auair_", "").replace("K10_", "")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    rows = list(csv.DictReader(args.csv.open()))
    families = ["Dirichlet", "Natural (sequência/sessão)", "Altitude (telemetria)"]
    colors = {"Dirichlet": "#003366",
              "Natural (sequência/sessão)": "#cc6600",
              "Altitude (telemetria)": "#006633"}
    # Ordena: Dirichlet, natural, altitude
    rows.sort(key=lambda r: (families.index(family_of(r["partition"]))
                             if family_of(r["partition"]) in families else 99,
                             r["partition"]))

    n = len(rows)
    fams = [family_of(r["partition"]) for r in rows]
    fam_set = sorted(set(fams), key=lambda x: families.index(x) if x in families else 99)
    fam_color = [colors.get(f, "gray") for f in fams]
    names = [label_of(r["partition"]) for r in rows]
    label_kl = [float(r["label_kl_avg"]) for r in rows]
    feat_kl  = [float(r["feat_kl_avg"]) if r.get("feat_kl_avg") not in (None, "", "None") else 0 for r in rows]
    cov_sz   = [float(r["cov_size"]) for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    titles = ["Label skew\n($D_{KL}$ avg)",
              "Feature/quality skew\n($D_{KL}$ avg)",
              "Quantity skew\n(CoV do nº de imgs)"]
    metrics = [label_kl, feat_kl, cov_sz]

    x = np.arange(n)
    for ax, t, m in zip(axes, titles, metrics):
        ax.bar(x, m, color=fam_color, edgecolor="black", linewidth=0.5)
        ax.set_title(t, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=60, ha="right", fontsize=7)
        ax.grid(True, axis="y", linestyle=":", alpha=0.4)

    # legenda única (uma vez)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[f]) for f in fam_set]
    fig.legend(handles, fam_set, loc="upper center", ncol=len(fam_set),
               fontsize=9, frameon=False, bbox_to_anchor=(0.5, 1.04))

    if args.title:
        fig.suptitle(args.title, y=1.10, fontsize=11, fontweight="bold")

    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight", dpi=150)
    print(f"[ok] {args.out}")


if __name__ == "__main__":
    main()
