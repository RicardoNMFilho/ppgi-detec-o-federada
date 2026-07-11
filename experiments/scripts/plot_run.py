#!/usr/bin/env python3
"""Gera gráficos de convergência (train/test accuracy × round) para uma ou
mais runs do NIID-Bench.

Uso:
    python scripts/plot_run.py runs/004_fedavg_dir05_s0
    python scripts/plot_run.py runs/004_*           # todas FedAvg
    python scripts/plot_run.py                      # todas as runs

Saída: <run_dir>/convergence.png e <run_dir>/convergence.pdf
       runs/_aggregated/all_runs.png  (overlay de todas)
"""
import argparse
import csv
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # backend sem display
import matplotlib.pyplot as plt

EXP_ROOT = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/experiments")

# Tabela III, CIFAR-10, beta=0.5, 10 partes, 50 rodadas (em %).
PUBLISHED = {
    "fedavg":   (68.2, 0.7),
    "fedprox":  (67.9, 0.7),
    "scaffold": (69.8, 0.7),
}

ALG_COLOR = {
    "fedavg":   "#003366",  # ufamblue
    "fedprox":  "#cc6600",  # laranja
    "scaffold": "#006633",  # verde
    "fednova":  "#990066",  # vinho
}


def parse_run_name(name: str):
    """runs/004_fedavg_dir05_s0 -> ('fedavg', 0)."""
    parts = name.split("_")
    alg = parts[1] if len(parts) > 1 else "unknown"
    seed = int(parts[-1].lstrip("s")) if parts[-1].startswith("s") else 0
    return alg, seed


def load_metrics(run_dir: Path):
    """Lê metrics.csv e retorna lista de (round, train_acc, test_acc)."""
    csv_path = run_dir / "metrics.csv"
    if not csv_path.exists():
        print(f"[skip] {run_dir.name}: sem metrics.csv (rode parse_logs.py)",
              file=sys.stderr)
        return None
    rounds, train, test = [], [], []
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            if not row.get("test_acc"):
                continue
            rounds.append(int(row["round"]))
            train.append(float(row["train_acc"]) * 100)
            test.append(float(row["test_acc"]) * 100)
    return rounds, train, test


def plot_single(run_dir: Path):
    data = load_metrics(run_dir)
    if data is None:
        return
    rounds, train, test = data
    alg, seed = parse_run_name(run_dir.name)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(rounds, train, label="Train acc",
            color="#888", linestyle="--", linewidth=1.4)
    ax.plot(rounds, test, label="Test acc",
            color=ALG_COLOR.get(alg, "#003366"), linewidth=2)

    # linha horizontal do número publicado
    if alg in PUBLISHED:
        mean, std = PUBLISHED[alg]
        ax.axhline(mean, color="red", linestyle=":", linewidth=1.2,
                   label=f"Paper: {mean:.1f} ± {std:.1f}%")
        ax.axhspan(mean - std, mean + std, color="red", alpha=0.08)

    ax.set_xlabel("Rodada de comunicação")
    ax.set_ylabel("Acurácia (%)")
    ax.set_xlim(0, max(rounds))
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", fontsize=9)
    final_acc = test[-1]
    ax.set_title(
        f"{alg.upper()} — seed {seed} — CIFAR-10, Dir(0.5), 10 clientes\n"
        f"Acurácia final: {final_acc:.2f}%"
    )

    for ext in ("png", "pdf"):
        out = run_dir / f"convergence.{ext}"
        fig.savefig(out, bbox_inches="tight", dpi=150)
        print(f"[ok]   {run_dir.name} -> {out.relative_to(EXP_ROOT)}")
    plt.close(fig)


def plot_overlay(run_dirs):
    """Sobrepõe curvas de teste de todas as runs em um único gráfico."""
    fig, ax = plt.subplots(figsize=(9, 5))
    plotted = 0
    for rd in run_dirs:
        data = load_metrics(rd)
        if data is None:
            continue
        rounds, _, test = data
        alg, seed = parse_run_name(rd.name)
        ax.plot(rounds, test,
                color=ALG_COLOR.get(alg, "#666"),
                linewidth=1.6, alpha=0.85,
                label=f"{alg} s{seed}")
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return

    # Linhas dos números publicados
    for alg, (mean, std) in PUBLISHED.items():
        ax.axhline(mean, color=ALG_COLOR[alg],
                   linestyle=":", linewidth=1.0, alpha=0.5)

    ax.set_xlabel("Rodada de comunicação")
    ax.set_ylabel("Acurácia de teste (%)")
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", fontsize=9, ncol=2)
    ax.set_title("Replicação NIID-Bench — CIFAR-10, Dir(0.5), 10 clientes")

    out_dir = EXP_ROOT / "runs" / "_aggregated"
    out_dir.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        out = out_dir / f"all_runs.{ext}"
        fig.savefig(out, bbox_inches="tight", dpi=150)
        print(f"[ok]   overlay -> {out.relative_to(EXP_ROOT)}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*",
                    help="run dirs (default: runs/0*_*_dir05_s*)")
    args = ap.parse_args()

    if args.paths:
        targets = []
        for p in args.paths:
            if "*" in p:
                targets.extend(Path(x) for x in glob.glob(p))
            else:
                targets.append(Path(p).resolve())
    else:
        targets = sorted((EXP_ROOT / "runs").glob("0*_*_dir05_s*"))

    targets = [t for t in targets if t.is_dir()]
    for rd in targets:
        plot_single(rd)
    if len(targets) >= 2:
        plot_overlay(targets)


if __name__ == "__main__":
    main()
