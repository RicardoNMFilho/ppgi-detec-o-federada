#!/usr/bin/env python3
"""Projeção t-SNE 2D dos embeddings YOLOv8-nano do AU-AIR.

Computa um único t-SNE sobre uma subamostra global (~4k pontos) para que
os dois painéis compartilhem o mesmo layout 2D, e colore os pontos por
cliente sob duas estratégias de particionamento: natural por sessão de
voo (esquerda) e Dirichlet alpha=0.5 seed 0 (direita).

A visualização torna explícita a métrica de feature-skew Wasserstein-1:
sob a partição natural os clientes ocupam regiões distintas do manifold;
sob Dirichlet, todos compartilham o mesmo manifold global.

Uso:
    python plot_feature_tsne.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

EXP_ROOT = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/experiments")
EMB_PATH = EXP_ROOT / "analysis/cache/embeddings.npy"
STEMS_PATH = EXP_ROOT / "analysis/cache/image_stems.npy"
PARTS_DIR = EXP_ROOT / "data/auair/partitions"

OUT_PAPER = Path(
    "/home/ricardo.filho/workspace/ppgi-detec-o-federada/Paper-ENIAC2026/fig/feat_tsne.png"
)
OUT_APR = Path(
    "/home/ricardo.filho/workspace/ppgi-detec-o-federada/Apresentação/img/results/feat_tsne.png"
)
OUT_QUALI = Path(
    "/home/ricardo.filho/workspace/ppgi-detec-o-federada/QualiMestradoPPGI_RicardoMiranda/fig/results/feat_tsne.png"
)

PARTITIONS = [
    ("Natural por sessão de voo", "natural_bysession_K8"),
    (r"Dirichlet $\alpha = 0{,}5$", "dirichlet_alpha0.5_K8_s0"),
]

PCA_DIM = 32
N_SAMPLE = 4000
PERPLEXITY = 30
SEED = 42


def stems_for_partition(pname):
    pdir = PARTS_DIR / pname
    out = {}
    for cdir in sorted(pdir.glob("client_*")):
        k = int(cdir.name.split("_")[1])
        stems = []
        for line in (cdir / "train.txt").read_text().splitlines():
            line = line.strip()
            if line:
                stems.append(Path(line).stem)
        out[k] = stems
    return out


def main():
    emb = np.load(EMB_PATH)
    stems = np.load(STEMS_PATH, allow_pickle=True)
    print(f"[info] embeddings {emb.shape}; stems {len(stems)}")

    rng = np.random.default_rng(SEED)
    n_total = len(emb)
    sampled = rng.choice(n_total, size=min(N_SAMPLE, n_total), replace=False)

    pca = PCA(n_components=PCA_DIM, random_state=SEED).fit(emb)
    emb32 = pca.transform(emb[sampled])

    print(f"[info] rodando t-SNE em {emb32.shape[0]} pontos x {PCA_DIM} dims")
    tsne = TSNE(
        n_components=2,
        perplexity=PERPLEXITY,
        init="pca",
        random_state=SEED,
        n_jobs=-1,
    )
    Z = tsne.fit_transform(emb32)
    sampled_stems = stems[sampled]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))
    cmap = plt.get_cmap("tab10")

    for ax, (title, pname) in zip(axes, PARTITIONS):
        clients = stems_for_partition(pname)
        stem_to_k = {s: k for k, slist in clients.items() for s in slist}
        y = np.array([stem_to_k.get(s, -1) for s in sampled_stems])

        for k in sorted(set(int(v) for v in y) - {-1}):
            mask = y == k
            ax.scatter(
                Z[mask, 0],
                Z[mask, 1],
                s=8,
                alpha=0.65,
                color=cmap(k % 10),
                label=f"cliente {k}",
                linewidths=0,
            )
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=8,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    for out in (OUT_PAPER, OUT_APR, OUT_QUALI):
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        pdf_out = out.with_suffix(".pdf")
        fig.savefig(pdf_out, bbox_inches="tight")
        print(f"[ok] {out}")
        print(f"[ok] {pdf_out}")


if __name__ == "__main__":
    main()
