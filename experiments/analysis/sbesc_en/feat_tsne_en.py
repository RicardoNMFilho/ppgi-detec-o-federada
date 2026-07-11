#!/usr/bin/env python3
"""SBESC (English) t-SNE of YOLOv8-nano embeddings, colored by client.

Vector PDF + PNG. One shared 2D t-SNE over a global subsample; the two panels
color the same points by client under the natural and Dirichlet alpha=0.5
partitions.

Output: <repo>/manuscripts/papers/sbesc2026/fig/feat_tsne.{pdf,png}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

REPO = Path(__file__).resolve().parents[3]
CACHE = REPO / "experiments" / "analysis" / "cache"
PARTS = REPO / "experiments" / "data" / "auair" / "partitions"
FIG = REPO / "manuscripts" / "papers" / "sbesc2026" / "fig"

PARTITIONS = [
    ("Natural (per-flight session)", "natural_bysession_K8"),
    (r"Dirichlet $\alpha=0.5$", "dirichlet_alpha0.5_K8_s0"),
]
PCA_DIM, N_SAMPLE, PERPLEXITY, SEED = 32, 4000, 30, 42


def stems_for_partition(pname):
    out = {}
    for cdir in sorted((PARTS / pname).glob("client_*")):
        k = int(cdir.name.split("_")[1])
        out[k] = [Path(l.strip()).stem
                  for l in (cdir / "train.txt").read_text().splitlines()
                  if l.strip()]
    return out


def main():
    emb = np.load(CACHE / "embeddings.npy")
    stems = np.load(CACHE / "image_stems.npy", allow_pickle=True)
    rng = np.random.default_rng(SEED)
    sampled = rng.choice(len(emb), size=min(N_SAMPLE, len(emb)), replace=False)
    emb32 = PCA(n_components=PCA_DIM, random_state=SEED).fit(emb).transform(emb[sampled])
    Z = TSNE(n_components=2, perplexity=PERPLEXITY, init="pca",
             random_state=SEED, n_jobs=-1).fit_transform(emb32)
    sampled_stems = stems[sampled]

    plt.rcParams.update({"font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))
    cmap = plt.get_cmap("tab10")
    for ax, (title, pname) in zip(axes, PARTITIONS):
        stem_to_k = {s: k for k, sl in stems_for_partition(pname).items() for s in sl}
        y = np.array([stem_to_k.get(s, -1) for s in sampled_stems])
        for k in sorted(set(int(v) for v in y) - {-1}):
            mask = y == k
            ax.scatter(Z[mask, 0], Z[mask, 1], s=8, alpha=0.65,
                       color=cmap(k % 10), label=f"Client {k}", linewidths=0)
        ax.set_title(title, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=8, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = FIG / f"feat_tsne.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        print(f"[ok] {p}")


if __name__ == "__main__":
    main()
