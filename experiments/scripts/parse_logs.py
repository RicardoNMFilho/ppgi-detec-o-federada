#!/usr/bin/env python3
"""Extrai métricas por rodada de runs/<NNN>_*/experiment_log-*.log e gera metrics.csv.

Uso:
    python scripts/parse_logs.py                       # processa todas as runs
    python scripts/parse_logs.py runs/004_*            # processa um padrão
"""
import argparse
import csv
import glob
import re
import sys
from pathlib import Path

EXP_ROOT = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/experiments")

# Linhas do experiment_log que nos interessam:
#   05-07 09:38 INFO     in comm round:0
#   05-07 09:38 INFO     >> Global Model Train accuracy: 0.968300
#   05-07 09:38 INFO     >> Global Model Test accuracy:  0.971700
RE_ROUND = re.compile(r"in comm round:\s*(\d+)")
RE_TRAIN = re.compile(r">> Global Model Train accuracy:\s*([0-9.]+)")
RE_TEST  = re.compile(r">> Global Model Test accuracy:\s*([0-9.]+)")
RE_TS    = re.compile(r"^(\d{2}-\d{2})\s+(\d{2}:\d{2})")


def parse_run(run_dir: Path) -> int:
    """Lê o último experiment_log-*.log do run_dir e escreve metrics.csv ao lado.

    Retorna o número de rodadas extraídas.
    """
    logs = sorted(run_dir.glob("experiment_log-*.log"))
    if not logs:
        print(f"[skip] {run_dir.name}: sem experiment_log", file=sys.stderr)
        return 0
    log = logs[-1]

    rounds = []
    current = {}
    with log.open() as f:
        for line in f:
            m_round = RE_ROUND.search(line)
            if m_round:
                if current:
                    rounds.append(current)
                ts_m = RE_TS.match(line)
                current = {
                    "round": int(m_round.group(1)),
                    "ts": f"{ts_m.group(1)} {ts_m.group(2)}" if ts_m else "",
                    "train_acc": None,
                    "test_acc": None,
                }
                continue
            m_train = RE_TRAIN.search(line)
            if m_train and current:
                current["train_acc"] = float(m_train.group(1))
                continue
            m_test = RE_TEST.search(line)
            if m_test and current:
                current["test_acc"] = float(m_test.group(1))
        if current:
            rounds.append(current)

    out = run_dir / "metrics.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["round", "ts", "train_acc", "test_acc"])
        w.writeheader()
        for r in rounds:
            w.writerow(r)
    print(f"[ok]   {run_dir.name}: {len(rounds)} rodadas -> {out.relative_to(EXP_ROOT)}")
    return len(rounds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*",
                    help="caminhos ou padrões de runs (default: runs/0*_*)")
    args = ap.parse_args()

    if args.paths:
        targets = []
        for p in args.paths:
            if "*" in p:
                targets.extend(Path(x) for x in glob.glob(p))
            else:
                targets.append(Path(p).resolve())
    else:
        targets = sorted((EXP_ROOT / "runs").glob("0*_*"))

    total = 0
    for run_dir in targets:
        if run_dir.is_dir():
            total += parse_run(run_dir)
    print(f"\nTotal: {total} rodadas extraídas em {len(targets)} runs.")


if __name__ == "__main__":
    main()
