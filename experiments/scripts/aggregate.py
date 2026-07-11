#!/usr/bin/env python3
"""Agrega metrics.csv de cada run em replication_table.csv.

Compara cada (algoritmo, seed) com os números publicados na Tabela III de
Li et al. (2022), CIFAR-10 + Dirichlet beta=0.5.

Saída: runs/_aggregated/replication_table.csv com colunas:
    algorithm, seed, final_test_acc, published_mean, published_std,
    delta_pp, within_2pp
"""
import csv
from pathlib import Path

EXP_ROOT = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/experiments")

# Tabela III, CIFAR-10, beta=0.5, 10 partes, 50 rodadas (acurácia de teste em %).
PUBLISHED = {
    "fedavg":   (68.2, 0.7),
    "fedprox":  (67.9, 0.7),
    "scaffold": (69.8, 0.7),
}


def discover_runs():
    """Acha pastas runs/0NN_<alg>_dir05_s<seed>/ e infere (alg, seed)."""
    rows = []
    for run_dir in sorted((EXP_ROOT / "runs").glob("0*_*_dir05_s*")):
        name = run_dir.name
        if "ABORTED" in name or not run_dir.is_dir():
            continue
        # NNN_<alg>_dir05_s<seed>
        parts = name.split("_")
        alg = parts[1]
        try:
            seed = int(parts[-1].lstrip("s"))
        except ValueError:
            continue
        metrics_csv = run_dir / "metrics.csv"
        if not metrics_csv.exists():
            print(f"[skip] {name}: sem metrics.csv (rode parse_logs.py primeiro)")
            continue
        with metrics_csv.open() as f:
            reader = csv.DictReader(f)
            test_accs = [float(r["test_acc"]) for r in reader if r["test_acc"]]
        if not test_accs:
            print(f"[skip] {name}: metrics.csv sem test_acc")
            continue
        final_acc = test_accs[-1] * 100  # normaliza para %
        rows.append({"algorithm": alg, "seed": seed,
                     "final_test_acc": final_acc, "run": name})
    return rows


def main():
    rows = discover_runs()
    if not rows:
        print("Nenhuma run com metrics.csv encontrada.")
        return

    out_dir = EXP_ROOT / "runs" / "_aggregated"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / "replication_table.csv"

    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "algorithm", "seed", "run", "final_test_acc",
            "published_mean", "published_std", "delta_pp", "within_2pp",
        ])
        for r in rows:
            mean, std = PUBLISHED.get(r["algorithm"], (None, None))
            if mean is None:
                continue
            delta = r["final_test_acc"] - mean
            within = abs(delta) <= 2.0
            w.writerow([
                r["algorithm"], r["seed"], r["run"],
                f"{r['final_test_acc']:.2f}",
                f"{mean:.2f}", f"{std:.2f}",
                f"{delta:+.2f}", "True" if within else "False",
            ])
    print(f"OK -> {out.relative_to(EXP_ROOT)}")

    # Resumo por algoritmo (média ± std das nossas 3 sementes)
    by_alg = {}
    for r in rows:
        by_alg.setdefault(r["algorithm"], []).append(r["final_test_acc"])
    print("\n=== Resumo (média ± std das nossas sementes) ===")
    print(f"{'algoritmo':<10} {'nosso':<18} {'publicado':<18} {'delta (pp)':<12}")
    print("-" * 60)
    for alg, accs in by_alg.items():
        n = len(accs)
        m = sum(accs) / n
        s = (sum((a - m) ** 2 for a in accs) / n) ** 0.5 if n > 1 else 0
        pm, ps = PUBLISHED[alg]
        print(f"{alg:<10} {m:.2f} ± {s:.2f}{'':<6} {pm:.2f} ± {ps:.2f}{'':<6} {m - pm:+.2f}")


if __name__ == "__main__":
    main()
