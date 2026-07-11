#!/usr/bin/env python3
"""Figura comparativa: Dirichlet (sintético) × Natural (por sequência).

Layout 2x2:
  [Dirichlet α=0.5]  classe          |  resolução
  [Natural random ]  classe          |  resolução

Mostra que o Dirichlet induz apenas label-skew (resolução uniforme entre clientes),
enquanto a partição natural induz simultaneamente label + feature skew.

Uso:
    python plot_dirichlet_vs_natural.py \\
        --dirichlet partition_K10_alpha0.5_s0.json \\
        --natural   partition_natural_random_K10_s0.json \\
        --images-dir data/visdrone/VisDrone2019-DET-train/images \\
        --out fig_dirichlet_vs_natural.png
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tqdm import tqdm

VISDRONE_CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]


def resolutions_for_dirichlet(partition_json, images_dir: Path):
    """Para uma partição Dirichlet (com client_images), calcula resolução por cliente."""
    d = json.loads(partition_json.read_text())
    out = {}
    # cache: stem -> resolution
    cache = {}
    for k_str, imgs in d["client_images"].items():
        k = int(k_str)
        r_counts = Counter()
        for stem in imgs:
            if stem not in cache:
                p = images_dir / (stem + ".jpg")
                if p.exists():
                    with Image.open(p) as im:
                        cache[stem] = im.size
                else:
                    cache[stem] = None
            r = cache[stem]
            if r:
                r_counts[r] += 1
        out[k] = r_counts
    # stats de classes a partir do 'stats'
    classes = {int(k): {int(c): n for c, n in v.items()}
              for k, v in d["stats"].items()}
    return d["config"], classes, out


def matrices_for_natural(partition_json):
    """Partição natural já carrega classes e resoluções."""
    d = json.loads(partition_json.read_text())
    cfg = d["config"]
    classes = {int(k): {int(c): n for c, n in s.get("class_counts", {}).items()}
              for k, s in d["stats"].items()}
    resolutions = {}
    for k, s in d["stats"].items():
        r_counter = Counter()
        for r_str, n in s.get("resolutions", {}).items():
            w, h = map(int, r_str.split("x"))
            r_counter[(w, h)] = n
        resolutions[int(k)] = r_counter
    return cfg, classes, resolutions


def build_matrices(classes_dict, resolutions_dict, n_clients):
    # matriz classes [n_classes][n_clients]
    n_classes = 10
    class_mat = np.zeros((n_classes, n_clients), dtype=int)
    for k, c_counts in classes_dict.items():
        for c, n in c_counts.items():
            if 0 <= c < n_classes:
                class_mat[c, k] = n
    # resoluções: união dos clientes
    all_res = sorted({r for d in resolutions_dict.values() for r in d})
    res_mat = np.zeros((len(all_res), n_clients), dtype=int)
    for k, r_counts in resolutions_dict.items():
        for r, n in r_counts.items():
            if r in all_res:
                res_mat[all_res.index(r), k] = n
    return class_mat, res_mat, all_res


def stacked_bar(ax, mat, labels, cmap_name, title, ylabel, n_clients):
    cmap = plt.get_cmap(cmap_name)
    bottom = np.zeros(n_clients)
    x = np.arange(n_clients)
    for i in range(mat.shape[0]):
        ax.bar(x, mat[i], bottom=bottom, color=cmap(i % cmap.N),
               label=labels[i], width=0.78, edgecolor="white", linewidth=0.4)
        bottom += mat[i]
    ax.set_xticks(x)
    ax.set_xticklabels([f"k{i}" for i in range(n_clients)], fontsize=8)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirichlet", required=True, type=Path)
    ap.add_argument("--natural", required=True, type=Path)
    ap.add_argument("--images-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    print("[1/3] computando resoluções para Dirichlet ...")
    d_cfg, d_classes, d_res = resolutions_for_dirichlet(args.dirichlet, args.images_dir)
    print("[2/3] lendo partição natural ...")
    n_cfg, n_classes, n_res = matrices_for_natural(args.natural)
    K = d_cfg["n_clients"]
    assert n_cfg["n_clients"] == K, "K diferente entre partições"

    print("[3/3] montando figura ...")
    d_class_mat, d_res_mat, all_res = build_matrices(d_classes, d_res, K)
    # alinhar res_mat da natural ao mesmo all_res
    all_res_union = sorted(set(all_res) | {r for d in n_res.values() for r in d})
    d_res_mat_full = np.zeros((len(all_res_union), K), dtype=int)
    for i, r in enumerate(all_res):
        d_res_mat_full[all_res_union.index(r)] = d_res_mat[i]
    n_class_mat, _, _ = build_matrices(n_classes, n_res, K)
    n_res_mat = np.zeros((len(all_res_union), K), dtype=int)
    for k, r_counter in n_res.items():
        for r, n in r_counter.items():
            n_res_mat[all_res_union.index(r), k] = n

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)

    res_labels = [f"{w}×{h}" for (w, h) in all_res_union]

    # Linha 1: Dirichlet
    stacked_bar(axes[0, 0], d_class_mat, VISDRONE_CLASSES, "tab10",
                f"Dirichlet (α={d_cfg['alpha']}) — classe dominante",
                "Imagens", K)
    stacked_bar(axes[0, 1], d_res_mat_full, res_labels, "Set2",
                f"Dirichlet (α={d_cfg['alpha']}) — resolução",
                "Imagens", K)

    # Linha 2: Natural
    stacked_bar(axes[1, 0], n_class_mat, VISDRONE_CLASSES, "tab10",
                f"Natural (estratégia: {n_cfg['strategy']}) — classe dominante",
                "Imagens", K)
    stacked_bar(axes[1, 1], n_res_mat, res_labels, "Set2",
                f"Natural (estratégia: {n_cfg['strategy']}) — resolução",
                "Imagens", K)

    for ax in axes[1]:
        ax.set_xlabel("Cliente", fontsize=9)

    # Legendas — uma à direita de cada coluna
    axes[0, 0].legend(loc="center left", bbox_to_anchor=(-0.32, 0.5),
                      fontsize=7, frameon=False, title="classe")
    axes[0, 1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
                      fontsize=7, frameon=False, title="resolução")
    axes[1, 0].legend(loc="center left", bbox_to_anchor=(-0.32, 0.5),
                      fontsize=7, frameon=False, title="classe")
    axes[1, 1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
                      fontsize=7, frameon=False, title="resolução")

    fig.suptitle("VisDrone-DET, K=10 clientes — Dirichlet sintético vs. partição natural por sequência",
                 fontsize=11, fontweight="bold", y=1.00)
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight", dpi=150)
    print(f"[ok] {args.out}")


if __name__ == "__main__":
    main()
