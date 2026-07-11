#!/usr/bin/env python3
"""Mapa de pattern skew: Dirichlet (sintético) × Natural (por voo) × tipo de skew.

Lê o CSV produzido por partition_metrics.py e gera duas figuras:
  - skew_map.png: barras agrupadas (label_kl, feat_kl, cov_size) por estratégia,
                  médias ± desvio entre seeds para Dirichlet.
  - skew_map_per_seed.png: variante mostrando cada seed individual (sem agregar),
                  útil pra ver variância.

Uso:
    python plot_skew_map.py /tmp/skew_metrics_K8.csv --out fig/skew_map.png
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_rows(csv_path: Path):
    rows = []
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def strategy_of(name: str):
    """Mapeia nome do arquivo para rótulo curto e seed (se houver)."""
    n = name.replace("auair_", "")
    if "dirichlet" in n and "alpha0.3" in n:
        return r"Dirichlet $\alpha=0{,}3$", n.split("_s")[-1]
    if "dirichlet" in n and "alpha0.5" in n:
        return r"Dirichlet $\alpha=0{,}5$", n.split("_s")[-1]
    if "natural" in n and "by-session" in n:
        return "Natural (1 voo/cliente)", ""
    return n, ""


def aggregate(rows):
    """Agrupa por estratégia. Retorna {strategy: {metric: [values]}}."""
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        s, _ = strategy_of(r["partition"])
        for k in ("label_kl_avg", "feat_kl_avg", "feat_w1_avg",
                  "cov_size", "label_kl_max"):
            try:
                by[s][k].append(float(r[k]))
            except (ValueError, KeyError, TypeError):
                pass
    return by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows = load_rows(args.csv)
    by = aggregate(rows)

    # Ordem fixa: Dir 0.5, Dir 0.3, Natural (mesma ordem de severidade)
    order = [
        r"Dirichlet $\alpha=0{,}5$",
        r"Dirichlet $\alpha=0{,}3$",
        "Natural (1 voo/cliente)",
    ]
    metrics = [
        ("label_kl_avg", "Label skew\n(KL classes)"),
        ("feat_w1_avg",  r"Feature skew" "\n" r"($W_1$ embeddings)"),
        ("cov_size",     "Quantity skew\n(CoV |D_k|)"),
    ]

    # Cores neutras (impressão B/W amigável)
    colors = ["#4878d0", "#ee854a", "#6acc64"]
    edge_color = "black"

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))

    for ax, (key, title) in zip(axes, metrics):
        means = [np.mean(by[s][key]) if by[s][key] else 0 for s in order]
        stds = [np.std(by[s][key]) if len(by[s][key]) > 1 else 0 for s in order]
        x = np.arange(len(order))
        bars = ax.bar(x, means, yerr=stds, capsize=4,
                      color=colors, edgecolor=edge_color, linewidth=0.7,
                      error_kw={"elinewidth": 1.0, "ecolor": "#333"})
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=20, ha="right", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        # anota o valor em cima de cada barra
        for xi, (m, s) in enumerate(zip(means, stds)):
            label = f"{m:.3f}" + (f"±{s:.3f}" if s > 0 else "")
            ax.text(xi, m + max(means) * 0.02, label,
                    ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, max(means) * 1.25 if max(means) > 0 else 1)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    # PDF irmão para o LaTeX (vector)
    pdf_out = args.out.with_suffix(".pdf")
    fig.savefig(pdf_out, bbox_inches="tight")
    print(f"[ok] {args.out}")
    print(f"[ok] {pdf_out}")


if __name__ == "__main__":
    main()
