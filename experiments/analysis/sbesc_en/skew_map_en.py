#!/usr/bin/env python3
"""SBESC (English) skew map: label / feature / quantity skew per regime.

Vector PDF + PNG. Label-KL and quantity-CoV come from the per-partition skew
metrics CSV; feature-W1 from the embedding-based Wasserstein-1 CSV. Dirichlet
values are averaged over seeds {0,1,2}.

Output: <repo>/manuscripts/papers/sbesc2026/fig/skew_map_K8.{pdf,png}
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
CACHE = REPO / "experiments" / "analysis" / "cache"
FIG = REPO / "manuscripts" / "papers" / "sbesc2026" / "fig"
SKEW_CSV = CACHE / "skew_metrics_K8.csv"
W1_CSV = CACHE / "feature_skew_w1.csv"

COLORS = ["#4878d0", "#ee854a", "#6acc64"]
ORDER = [r"Dirichlet $\alpha=0.5$", r"Dirichlet $\alpha=0.3$",
         "Natural\n(per-flight)"]


def regime(name):
    if "alpha0.3" in name:
        return ORDER[1]
    if "alpha0.5" in name:
        return ORDER[0]
    if "natural" in name:
        return ORDER[2]
    return None


def mean_by_regime(csv_path, col):
    acc = {k: [] for k in ORDER}
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            g = regime(r["partition"])
            if g is not None and r.get(col):
                acc[g].append(float(r[col]))
    return {k: (np.mean(v) if v else 0.0) for k, v in acc.items()}, \
           {k: (np.std(v) if len(v) > 1 else 0.0) for k, v in acc.items()}


def main():
    label_m, label_s = mean_by_regime(SKEW_CSV, "label_kl_avg")
    quant_m, quant_s = mean_by_regime(SKEW_CSV, "cov_size")
    feat_m, feat_s = mean_by_regime(W1_CSV, "feat_w1_avg")

    panels = [
        ("Label skew\n(KL, class marginals)", label_m, label_s),
        (r"Feature skew" "\n" r"($W_1$, embeddings)", feat_m, feat_s),
        ("Quantity skew\n(CoV of $|\\mathcal{D}_k|$)", quant_m, quant_s),
    ]

    plt.rcParams.update({"font.size": 11})
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (title, m, s) in zip(axes, panels):
        vals = [m[k] for k in ORDER]
        errs = [s[k] for k in ORDER]
        x = np.arange(len(ORDER))
        ax.bar(x, vals, yerr=errs, capsize=4, color=COLORS,
               edgecolor="black", linewidth=0.7,
               error_kw={"elinewidth": 1.0, "ecolor": "#333"})
        ax.set_xticks(x)
        ax.set_xticklabels(ORDER, rotation=20, ha="right", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        top = max(vals) if max(vals) > 0 else 1
        for xi, (v, e) in enumerate(zip(vals, errs)):
            lbl = f"{v:.3f}" + (f"$\\pm${e:.3f}" if e > 0 else "")
            ax.text(xi, v + top * 0.02, lbl, ha="center", va="bottom",
                    fontsize=8)
        ax.set_ylim(0, top * 1.28)

    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = FIG / f"skew_map_K8.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        print(f"[ok] {p}")


if __name__ == "__main__":
    main()
