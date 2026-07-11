#!/usr/bin/env python3
"""Particionador AU-AIR por **altitude real** (via telemetria do drone).

Estratifica os frames em K buckets de altitude (quantis iguais), e atribui
cada bucket a um cliente. Isso induz feature/quality skew controlado pela
distância do drone ao solo --- diferente de label/feature/quality sintéticos.

Variantes:
  - quantile: K buckets de igual número de frames (uniforme em ranking)
  - uniform : K buckets de igual largura em metros (faixas fixas)

Uso:
    python auair_altitude.py \\
        --telemetry-csv frame_telemetry.csv \\
        --n-clients 5 --strategy quantile --out partition.json
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

AUAIR_CLASSES = ["Human", "Car", "Truck", "Van", "Motorbike", "Bicycle", "Bus", "Trailer"]


def load_telemetry(csv_path):
    """Retorna lista de dicts com chave altitude_m e image_name."""
    rows = []
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            rows.append({
                "image_name": r["image_name"],
                "altitude_m": float(r["altitude_m"]),
                "n_boxes": int(r["n_boxes"]),
            })
    return rows


def assign_classes(rows, labels_dir):
    """Para cada frame, anexa Counter de classes a partir do label YOLO."""
    out = []
    for r in rows:
        stem = Path(r["image_name"]).stem
        lf = labels_dir / (stem + ".txt")
        c_counts = Counter()
        if lf.exists():
            for line in lf.read_text().splitlines():
                parts = line.split()
                if parts:
                    try:
                        c_counts[int(parts[0])] += 1
                    except ValueError:
                        pass
        r2 = dict(r)
        r2["classes"] = c_counts
        out.append(r2)
    return out


def partition_quantile(rows, n_clients):
    """K buckets por quantil de altitude (igual nº de frames)."""
    sorted_rows = sorted(rows, key=lambda r: r["altitude_m"])
    edges = np.linspace(0, len(sorted_rows), n_clients + 1, dtype=int)
    client_rows = {}
    bucket_edges = {}
    for k in range(n_clients):
        s, e = edges[k], edges[k + 1]
        client_rows[k] = sorted_rows[s:e]
        alts = [r["altitude_m"] for r in client_rows[k]]
        bucket_edges[k] = (min(alts), max(alts))
    return client_rows, bucket_edges


def partition_uniform(rows, n_clients):
    """K buckets de igual largura em metros (faixa total dividida por K)."""
    alts = [r["altitude_m"] for r in rows]
    lo, hi = min(alts), max(alts)
    edges = np.linspace(lo, hi, n_clients + 1)
    client_rows = {k: [] for k in range(n_clients)}
    bucket_edges = {k: (float(edges[k]), float(edges[k + 1])) for k in range(n_clients)}
    for r in rows:
        # bucket: índice tal que edges[i] <= alt < edges[i+1]; cap em K-1
        k = min(int(np.searchsorted(edges, r["altitude_m"], side="right") - 1), n_clients - 1)
        k = max(k, 0)
        client_rows[k].append(r)
    return client_rows, bucket_edges


def build_stats(client_rows, n_classes=8):
    out = {}
    for k, rs in client_rows.items():
        n_imgs = len(rs)
        n_boxes = sum(r["n_boxes"] for r in rs)
        c_counts = Counter()
        for r in rs:
            c_counts.update(r["classes"])
        alts = [r["altitude_m"] for r in rs]
        out[k] = {
            "n_images": n_imgs,
            "n_boxes": n_boxes,
            "altitude_min_m": min(alts) if alts else None,
            "altitude_max_m": max(alts) if alts else None,
            "altitude_mean_m": float(np.mean(alts)) if alts else None,
            "class_counts": {int(c): int(n) for c, n in c_counts.items()},
            "images": [r["image_name"] for r in rs],
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--telemetry-csv", required=True, type=Path)
    ap.add_argument("--labels-dir", required=True, type=Path)
    ap.add_argument("--n-clients", type=int, default=5)
    ap.add_argument("--strategy", choices=["quantile", "uniform"], default="quantile")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    print(f"[1/3] lendo telemetria {args.telemetry_csv} ...")
    rows = load_telemetry(args.telemetry_csv)
    print(f"      {len(rows)} frames")

    print(f"[2/3] anexando classes dos labels YOLO ...")
    rows = assign_classes(rows, args.labels_dir)

    print(f"[3/3] particionando ({args.strategy}, K={args.n_clients}) ...")
    if args.strategy == "quantile":
        client_rows, edges = partition_quantile(rows, args.n_clients)
    else:
        client_rows, edges = partition_uniform(rows, args.n_clients)

    stats = build_stats(client_rows, n_classes=len(AUAIR_CLASSES))
    out = {
        "config": {
            "strategy": args.strategy,
            "n_clients": args.n_clients,
            "n_classes": len(AUAIR_CLASSES),
            "classes": AUAIR_CLASSES,
            "n_frames_total": sum(len(rs) for rs in client_rows.values()),
            "bucket_edges_m": {str(k): list(v) for k, v in edges.items()},
        },
        "stats": {str(k): s for k, s in stats.items()},
    }
    args.out.write_text(json.dumps(out, indent=2))
    print(f"[ok] partição salva em {args.out}")
    sizes = [s["n_images"] for s in stats.values()]
    print(f"      imagens/cliente: min={min(sizes)} max={max(sizes)}")
    print(f"      faixa de altitude:")
    for k, (lo, hi) in edges.items():
        print(f"        k{k}: {lo:.2f}m – {hi:.2f}m  ({stats[k]['n_images']} imgs)")


if __name__ == "__main__":
    main()
