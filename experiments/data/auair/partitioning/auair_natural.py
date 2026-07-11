#!/usr/bin/env python3
"""Particionador natural AU-AIR por sessão de voo.

O nome do arquivo AU-AIR tem o padrão `frame_<YYYYMMDDhhmmss>_x_<num>.jpg`.
O timestamp identifica univocamente uma sessão de voo (8 sessões no total
no dataset). Cada sessão tem:
  - seu próprio perfil temporal de altitude/GPS;
  - duração e densidade de objetos próprios;
  - condições ambientais (hora do dia, etc.).

Estratégias:
  - by-session : cada cliente recebe uma sessão inteira (requer K = 8)
  - random     : sessões distribuídas aleatoriamente entre K clientes (>1 sessão/cliente)
  - balanced   : LPT — minimiza variância de nº de frames

Uso:
    python auair_natural.py \\
        --telemetry-csv data/auair/frame_telemetry.csv \\
        --labels-dir data/auair/labels \\
        --n-clients 8 --strategy by-session --seed 0 \\
        --out partition.json
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

AUAIR_CLASSES = ["Human", "Car", "Truck", "Van", "Motorbike", "Bicycle", "Bus", "Trailer"]
SESSION_RE = re.compile(r"^frame_(\d{14})_")


def session_of(image_name: str):
    m = SESSION_RE.match(image_name)
    return m.group(1) if m else None


def collect_sessions(csv_path: Path, labels_dir: Path):
    """Por sessão de voo: lista de image_names, altitudes, classes."""
    sessions = defaultdict(lambda: {"images": [], "altitudes": [], "classes": Counter()})
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            sess = session_of(r["image_name"])
            if not sess:
                continue
            sessions[sess]["images"].append(r["image_name"])
            sessions[sess]["altitudes"].append(float(r["altitude_m"]))
            # classes via label file
            stem = Path(r["image_name"]).stem
            lf = labels_dir / (stem + ".txt")
            if lf.exists():
                for line in lf.read_text().splitlines():
                    parts = line.split()
                    if parts:
                        try:
                            sessions[sess]["classes"][int(parts[0])] += 1
                        except ValueError:
                            continue
    return sessions


def partition_by_session(sessions, n_clients):
    """K clientes = K sessões. Falha se K != número de sessões."""
    n_sessions = len(sessions)
    if n_clients != n_sessions:
        print(f"  [aviso] --strategy by-session prefere K=={n_sessions}; "
              f"recebido K={n_clients}. Sessões adicionais serão fundidas.")
    sess_ids = sorted(sessions.keys())
    client_sess = {k: [] for k in range(n_clients)}
    for i, s in enumerate(sess_ids):
        client_sess[i % n_clients].append(s)
    return client_sess


def partition_random(sessions, n_clients, seed):
    rng = np.random.default_rng(seed)
    sess_ids = list(sessions.keys())
    rng.shuffle(sess_ids)
    client_sess = {k: [] for k in range(n_clients)}
    for i, s in enumerate(sess_ids):
        client_sess[i % n_clients].append(s)
    return client_sess


def partition_balanced(sessions, n_clients, seed):
    rng = np.random.default_rng(seed)
    ordered = sorted(sessions.keys(),
                    key=lambda s: (-len(sessions[s]["images"]), rng.random()))
    client_sess = {k: [] for k in range(n_clients)}
    loads = np.zeros(n_clients, dtype=int)
    for s in ordered:
        k = int(np.argmin(loads))
        client_sess[k].append(s)
        loads[k] += len(sessions[s]["images"])
    return client_sess


def build_stats(client_sess, sessions):
    out = {}
    for k, sids in client_sess.items():
        all_alts = []
        all_imgs = []
        class_counts = Counter()
        for s in sids:
            all_alts.extend(sessions[s]["altitudes"])
            all_imgs.extend(sessions[s]["images"])
            class_counts.update(sessions[s]["classes"])
        out[k] = {
            "n_sessions": len(sids),
            "sessions": sids,
            "n_images": len(all_imgs),
            "images": all_imgs,
            "n_boxes": sum(class_counts.values()),
            "altitude_min_m": float(min(all_alts)) if all_alts else None,
            "altitude_max_m": float(max(all_alts)) if all_alts else None,
            "altitude_mean_m": float(np.mean(all_alts)) if all_alts else None,
            "class_counts": {int(c): int(n) for c, n in class_counts.items()},
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--telemetry-csv", required=True, type=Path)
    ap.add_argument("--labels-dir", required=True, type=Path)
    ap.add_argument("--n-clients", type=int, default=8)
    ap.add_argument("--strategy", choices=["by-session", "random", "balanced"], default="by-session")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    print(f"[1/3] lendo sessões de voo ...")
    sessions = collect_sessions(args.telemetry_csv, args.labels_dir)
    print(f"      {len(sessions)} sessões, {sum(len(s['images']) for s in sessions.values())} frames")

    print(f"[2/3] partição {args.strategy}, K={args.n_clients}, seed={args.seed} ...")
    if args.strategy == "by-session":
        client_sess = partition_by_session(sessions, args.n_clients)
    elif args.strategy == "random":
        client_sess = partition_random(sessions, args.n_clients, args.seed)
    else:
        client_sess = partition_balanced(sessions, args.n_clients, args.seed)

    stats = build_stats(client_sess, sessions)
    out = {
        "config": {
            "strategy": args.strategy,
            "n_clients": args.n_clients,
            "seed": args.seed,
            "n_sessions_total": len(sessions),
            "n_classes": len(AUAIR_CLASSES),
            "classes": AUAIR_CLASSES,
        },
        "stats": {str(k): s for k, s in stats.items()},
    }
    args.out.write_text(json.dumps(out, indent=2))
    print(f"[ok] partição salva em {args.out}")
    sizes = [s["n_images"] for s in stats.values()]
    n_sess = [s["n_sessions"] for s in stats.values()]
    print(f"      imagens/cliente: min={min(sizes)} max={max(sizes)} média={sum(sizes)//len(sizes)}")
    print(f"      sessões/cliente: min={min(n_sess)} max={max(n_sess)}")
    print(f"      faixa de altitude por cliente:")
    for k in sorted(stats.keys()):
        s = stats[k]
        print(f"        k{k}: {s['altitude_min_m']:.1f}–{s['altitude_max_m']:.1f}m  "
              f"(média {s['altitude_mean_m']:.1f})  {s['n_images']} imgs")


if __name__ == "__main__":
    main()
