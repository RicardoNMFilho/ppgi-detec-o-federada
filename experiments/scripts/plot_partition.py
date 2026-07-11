#!/usr/bin/env python3
"""Extrai a estrutura de particionamento Dirichlet de um experiment_log e
gera um gráfico de barras empilhadas (cliente × classe).

Uso:
    python scripts/plot_partition.py runs/004_fedavg_dir05_s0
"""
import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_ROOT = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/experiments")

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def parse_data_stats(log_path: Path):
    """Lê experiment_log e extrai a linha 'Data statistics: {...}'."""
    text = log_path.read_text()
    m = re.search(r"Data statistics:\s*(\{.*?\})\s*\n", text)
    if not m:
        raise ValueError(f"Sem 'Data statistics' em {log_path}")
    # eval seguro: o dict só contém ints
    return eval(m.group(1))


def plot_partition(stats, out_path_no_ext, title=None, n_classes=10,
                   class_names=None):
    """Plota stacked bars: cliente no eixo x, classe na cor, contagem na altura."""
    n_clients = len(stats)
    matrix = np.zeros((n_classes, n_clients), dtype=int)
    for cid, classes in stats.items():
        for k, n in classes.items():
            matrix[k, cid] = n

    fig, ax = plt.subplots(figsize=(9, 5))
    cmap = plt.get_cmap("tab10")
    bottom = np.zeros(n_clients)
    x = np.arange(n_clients)
    for k in range(n_classes):
        label = class_names[k] if class_names else f"C{k}"
        ax.bar(x, matrix[k], bottom=bottom,
               color=cmap(k), label=label, width=0.78,
               edgecolor="white", linewidth=0.4)
        bottom += matrix[k]

    ax.set_xticks(x)
    ax.set_xticklabels([f"k{i}" for i in range(n_clients)])
    ax.set_xlabel("Cliente")
    ax.set_ylabel("Nº de imagens")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
              fontsize=8, frameon=False)
    ax.grid(True, axis="y", linestyle=":", alpha=0.4)
    if title:
        ax.set_title(title)
    fig.tight_layout()

    for ext in ("png", "pdf"):
        out = out_path_no_ext.with_suffix(f".{ext}")
        fig.savefig(out, bbox_inches="tight", dpi=150)
        print(f"[ok] {out.relative_to(EXP_ROOT)}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="diretório do run (ex: runs/004_fedavg_dir05_s0)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    log_path = next(run_dir.glob("experiment_log-*.log"))
    stats = parse_data_stats(log_path)

    # lê o alpha do experiment_arguments (formato: string Namespace, não JSON real)
    args_path = next(run_dir.glob("experiment_arguments-*.json"))
    args_text = args_path.read_text()
    m_alpha = re.search(r"beta=([\d.]+)", args_text)
    alpha = float(m_alpha.group(1)) if m_alpha else "?"
    title = (f"Particionamento Dirichlet $\\alpha={alpha}$ "
             f"em CIFAR-10, {len(stats)} clientes")

    out = run_dir / "partition"
    plot_partition(stats, out, title=title, n_classes=10,
                   class_names=CIFAR10_CLASSES)


if __name__ == "__main__":
    main()
