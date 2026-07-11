#!/usr/bin/env python3
"""Figura de overview do design de experimentos.

Diagrama em 4 camadas:
  1. Dataset AU-AIR e split estratificado
  2. Particionamento (Natural by-session K=8 vs Dirichlet K=8 α∈{0.3,0.5})
  3. Pipeline federado (FedAvg, FedProx, SCAFFOLD; 50 rounds × E=1 × B=64)
  4. Avaliação server-side por round

Uso:
    python plot_design_overview.py --out fig/design_overview.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


# Paleta neutra (B/W amigável)
C_DATA = "#dde6f2"
C_PART_NAT = "#c8e6c9"
C_PART_DIR = "#ffe0b2"
C_ALGO = "#d1c4e9"
C_EVAL = "#f8bbd0"
EDGE = "#333"


def box(ax, x, y, w, h, text, color, fontsize=10, weight="normal"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.0, edgecolor=EDGE, facecolor=color,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=weight)


def arrow(ax, x1, y1, x2, y2, label=None, label_offset=(0, 0.10)):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=14,
        linewidth=1.1, color=EDGE, shrinkA=2, shrinkB=2,
    )
    ax.add_patch(a)
    if label:
        ax.text((x1 + x2) / 2 + label_offset[0],
                (y1 + y2) / 2 + label_offset[1],
                label, ha="center", va="bottom",
                fontsize=8, style="italic", color="#555")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    W, H = 16, 11.5
    fig, ax = plt.subplots(figsize=(13.5, 9.7))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    # ===== Camada 1: Dataset =====
    box(ax, 4.5, 10.2, 7, 1.0,
        "AU-AIR (Bozcan e Kayacan, 2020)\n"
        "32 823 frames · 8 classes · 8 sessões de voo · telemetria síncrona",
        C_DATA, fontsize=10, weight="bold")

    box(ax, 1.5, 8.6, 3.2, 0.85, "Train\n22 976 frames", C_DATA, fontsize=10)
    box(ax, 6.4, 8.6, 3.2, 0.85, "Val\n4 923 frames", C_DATA, fontsize=10)
    box(ax, 11.3, 8.6, 3.2, 0.85, "Test\n4 924 frames", C_DATA, fontsize=10)
    arrow(ax, 8.0, 10.2, 3.1, 9.45)
    arrow(ax, 8.0, 10.2, 8.0, 9.45, "split 70/15/15  ·  seed 42",
          label_offset=(0, 0.02))
    arrow(ax, 8.0, 10.2, 12.9, 9.45)

    # ===== Camada 2: Particionamento =====
    # Trilha NATURAL
    box(ax, 0.3, 6.7, 7.0, 1.3,
        "Particionamento Natural por Sessão de Voo  ($K = 8$)\n"
        r"$\mathcal{D}_k = \{(x,y,s) : s = s_k\}$  —  1 voo/cliente, determinístico"
        "\n"
        "KL classes ≈ 0,09 (low label-skew)  ·  KL altitude ≈ 0,70 (high feature-skew)",
        C_PART_NAT, fontsize=10)
    # 8 mini-clientes natural
    nat_x = [0.4 + i * 0.85 for i in range(8)]
    for x in nat_x:
        box(ax, x, 5.55, 0.7, 0.65, "", C_PART_NAT, fontsize=8)
    ax.text(0.4 + 7 * 0.85 / 2 + 0.35, 5.35, "8 clientes (k=0..7)",
            ha="center", va="top", fontsize=8, style="italic", color="#555")

    # Trilha DIRICHLET
    box(ax, 8.6, 6.7, 7.1, 1.3,
        r"Baseline Dirichlet  ($K = 8$,  $\alpha \in \{0{,}3,\ 0{,}5\}$,  3 sementes)"
        "\n"
        r"$\pi_c \sim \text{Dir}(\alpha)$ por classe dominante  —  sintético"
        "\n"
        "KL classes ≈ 0,45–0,62 (high label-skew)  ·  KL altitude ≈ 0,01 (negligible feature-skew)",
        C_PART_DIR, fontsize=10)
    dir_x = [8.7 + i * 0.87 for i in range(8)]
    for x in dir_x:
        box(ax, x, 5.55, 0.72, 0.65, "", C_PART_DIR, fontsize=8)
    ax.text(8.7 + 7 * 0.87 / 2 + 0.36, 5.35, "8 clientes (k=0..7)",
            ha="center", va="top", fontsize=8, style="italic", color="#555")

    arrow(ax, 3.1, 8.6, 3.5, 8.0)  # train → natural
    arrow(ax, 3.1, 8.6, 11.5, 8.0)  # train → dirichlet

    # ===== Camada 3: Pipeline federado =====
    box(ax, 0.3, 3.3, 15.4, 1.7,
        "Pipeline Federado — Flower 1.30.0 (simulation, num_gpus=1)  ·  "
        "YOLOv8-nano (3 007 208 params, init de yolov8n_auair_init.pt)\n"
        r"$R = 50$ rounds  ·  $E = 1$ epoch local  ·  $B = 64$  ·  imgsz $640$  ·  "
        r"AdamW $\eta = 8{,}33 \times 10^{-4}$, momentum $0{,}9$, wd $5 \times 10^{-4}$"
        "\n"
        r"Servidor: agregação ponderada  "
        r"$w_{t+1} = \sum_k (|\mathcal{D}_k|/N) \cdot w_t^k$,  $N = 22\,976$"
        "  ·  seed efetiva por round: seed + 1000·t",
        "#f5f5f5", fontsize=9.5)

    # 3 algoritmos
    box(ax, 0.7, 1.5, 4.7, 1.3,
        "FedAvg\n"
        r"(McMahan et al., 2017)" "\n"
        r"loss base do YOLOv8",
        C_ALGO, fontsize=10)
    box(ax, 5.65, 1.5, 4.7, 1.3,
        r"FedProx  ($\mu = 0{,}01$)" "\n"
        r"(Li et al., 2020)" "\n"
        r"loss $+\ \frac{\mu}{2}\|w - w_t\|^2$",
        C_ALGO, fontsize=10)
    box(ax, 10.6, 1.5, 5.0, 1.3,
        "SCAFFOLD (Option II)\n"
        r"(Karimireddy et al., 2020)" "\n"
        r"loss $+\ \langle c - c_k, w \rangle$  ·  $c_k$ persistente",
        C_ALGO, fontsize=10)

    arrow(ax, 3.8, 6.7, 3.0, 5.0)  # natural → pipeline
    arrow(ax, 12.1, 6.7, 12.0, 5.0)  # dirichlet → pipeline
    arrow(ax, 3.0, 3.3, 3.0, 2.8)
    arrow(ax, 8.0, 3.3, 8.0, 2.8)
    arrow(ax, 13.0, 3.3, 13.0, 2.8)

    # ===== Camada 4: Avaliação =====
    box(ax, 1.8, 0.15, 12.4, 1.0,
        "Avaliação server-side a cada round  ·  model.val (Ultralytics) sobre Val (4 923 frames)\n"
        "Métricas: mAP@0,5 · mAP@0,5:0,95 · precision · recall  "
        " |  Teto centralizado (50 ep): mAP@0,5 $= 0{,}365$",
        C_EVAL, fontsize=10)
    arrow(ax, 3.0, 1.5, 4.5, 1.15)
    arrow(ax, 8.0, 1.5, 8.0, 1.15)
    arrow(ax, 13.0, 1.5, 11.5, 1.15)

    # Hardware footer (caption-style abaixo da camada 4)
    ax.text(W / 2, -0.35,
            "Hardware: GTX 1080 Ti 11 GB · 8 CPU · 62 GB RAM  ·  "
            "Software: Python 3.10.12 · PyTorch 2.3.1+cu121 · "
            "Ultralytics 8.4.53 · Flower 1.30.0",
            ha="center", va="top", fontsize=9, style="italic", color="#444")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    fig.savefig(args.out.with_suffix(".pdf"), bbox_inches="tight")
    print(f"[ok] {args.out}")
    print(f"[ok] {args.out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
