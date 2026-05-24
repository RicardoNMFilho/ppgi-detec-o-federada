#!/usr/bin/env python3
"""Extrai embeddings do backbone YOLOv8 + t-SNE/UMAP para investigar invariância
do modelo global à altitude do drone.

Amostra N imagens por (classe × bucket de altitude). Para cada uma:
  1. Extrai feature do último estágio do backbone (P5, antes do head)
  2. Aplica global-average-pooling -> vetor 1D
Em seguida, t-SNE para 2D e plota:
  - cor    = classe
  - marker = bucket de altitude

Interpretação:
  - Pontos da mesma classe agrupados (independente de altitude) -> invariância
  - Pontos da mesma classe separados por altitude  -> feature-skew real (dataset)
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

FED = Path("/home/ricardo/Documents/ppgi/Experimentos/fed_yolo")

AUAIR_CLASSES = [
    "Human", "Car", "Truck", "Van", "Motorbike", "Bicycle", "Bus", "Trailer",
]


def dominant_class(label_path: Path) -> int | None:
    text = label_path.read_text().strip()
    if not text:
        return None
    from collections import Counter
    c = Counter()
    for line in text.splitlines():
        parts = line.split()
        if parts:
            try:
                c[int(parts[0])] += 1
            except ValueError:
                pass
    return c.most_common(1)[0][0] if c else None


def load_image_tensor(img_path: Path, imgsz: int = 640):
    """Carrega imagem como tensor (1,3,H,W) normalizado [0,1]."""
    img = Image.open(img_path).convert("RGB").resize((imgsz, imgsz))
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    return torch.from_numpy(arr).unsqueeze(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/baseline_auair_50ep/weights/best.pt")
    ap.add_argument("--telemetry", default="data/auair/frame_telemetry.csv")
    ap.add_argument("--labels-dir", default="data/auair/labels")
    ap.add_argument("--images-dir", default="data/auair/images")
    ap.add_argument("--n-per-bin", type=int, default=8,
                    help="amostras por (classe x bucket)")
    ap.add_argument("--buckets", default="0,10,20,32",
                    help="bordas dos buckets de altitude (m), inclusivas")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", type=Path,
                    default=FED / "runs/feature_viz/tsne_features.png")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu",
                    help="cuda ou cpu (default cpu para não competir com FL)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    buckets = [float(x) for x in args.buckets.split(",")]
    bucket_names = [f"{buckets[i]:.0f}-{buckets[i+1]:.0f}m"
                    for i in range(len(buckets)-1)]
    n_buckets = len(buckets) - 1

    print(f"[1/4] indexando classes x altitude...")
    rows = []
    with open(FED / args.telemetry) as f:
        for r in csv.DictReader(f):
            stem = Path(r["image_name"]).stem
            alt = float(r["altitude_m"])
            lbl = FED / args.labels_dir / f"{stem}.txt"
            cls = dominant_class(lbl) if lbl.exists() else None
            if cls is None:
                continue
            bucket = None
            for i in range(n_buckets):
                if buckets[i] <= alt < buckets[i+1]:
                    bucket = i
                    break
            if bucket is None:
                continue
            rows.append((stem, cls, bucket, alt))

    # amostra n_per_bin por (classe, bucket)
    by_key = defaultdict(list)
    for stem, cls, b, alt in rows:
        by_key[(cls, b)].append((stem, alt))
    sampled = []
    for (cls, b), lst in by_key.items():
        rng.shuffle(lst)
        for stem, alt in lst[:args.n_per_bin]:
            sampled.append((stem, cls, b, alt))
    print(f"      {len(sampled)} amostras totais "
          f"({len(by_key)} pares classe x bucket preenchidos)")

    print(f"[2/4] extraindo features do backbone YOLOv8n ({args.weights})...")
    from ultralytics import YOLO
    model = YOLO(str(FED / args.weights))
    model.model.eval()
    device = args.device
    model.model.to(device)
    print(f"      device: {device}")

    # YOLOv8n: model.model[0..9]=backbone, [10..21]=neck, [22]=detect head
    # Vamos pegar a saída do último bloco do backbone (model.model[9] = SPPF)
    feats = []
    metadata = []
    with torch.no_grad():
        from tqdm import tqdm
        for stem, cls, b, alt in tqdm(sampled, desc="extraindo"):
            img_path = FED / args.images_dir / f"{stem}.jpg"
            if not img_path.exists():
                continue
            x = load_image_tensor(img_path, args.imgsz).to(device)
            # forward através do backbone até SPPF (idx 9)
            h = x
            for i, layer in enumerate(model.model.model[:10]):
                if hasattr(layer, "f") and isinstance(layer.f, list):
                    # camadas com múltiplas inputs — não devem ocorrer no backbone
                    continue
                h = layer(h)
            # global average pooling
            feat = h.mean(dim=[2, 3]).cpu().numpy().squeeze()
            feats.append(feat)
            metadata.append({"stem": stem, "class": cls, "bucket": b, "alt": alt})
    feats = np.stack(feats)
    print(f"      features shape: {feats.shape}")

    print(f"[3/4] t-SNE para 2D ...")
    from sklearn.manifold import TSNE
    tsne = TSNE(n_components=2, random_state=args.seed, perplexity=min(30, len(feats)//4))
    emb = tsne.fit_transform(feats)

    print(f"[4/4] plotando...")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 7))
    cmap = plt.get_cmap("tab10")
    markers = ["o", "s", "^", "D", "v"]  # um por bucket

    for cls in range(len(AUAIR_CLASSES)):
        for b in range(n_buckets):
            mask = [m["class"] == cls and m["bucket"] == b for m in metadata]
            if not any(mask):
                continue
            pts = emb[np.array(mask)]
            ax.scatter(pts[:, 0], pts[:, 1],
                       color=cmap(cls), marker=markers[b % len(markers)],
                       s=55, edgecolor="black", linewidth=0.4, alpha=0.8,
                       label=f"{AUAIR_CLASSES[cls]} · {bucket_names[b]}" if b == 0 else None)

    # legenda 1 (classe): cor
    class_handles = [plt.Line2D([], [], color=cmap(c), marker="o", linestyle="",
                                 markersize=8, label=AUAIR_CLASSES[c])
                     for c in range(len(AUAIR_CLASSES))]
    leg1 = ax.legend(handles=class_handles, loc="upper left", title="Classe",
                     fontsize=8, frameon=True, bbox_to_anchor=(1.02, 1.0))
    ax.add_artist(leg1)

    # legenda 2 (altitude): marker
    bucket_handles = [plt.Line2D([], [], color="gray", marker=markers[b % len(markers)],
                                  linestyle="", markersize=8, label=bucket_names[b])
                      for b in range(n_buckets)]
    ax.legend(handles=bucket_handles, loc="upper left", title="Altitude",
              fontsize=8, frameon=True, bbox_to_anchor=(1.02, 0.55))

    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    ax.set_title(f"Embeddings do backbone YOLOv8n (best.pt) — AU-AIR\n"
                 f"cor = classe, marcador = bucket de altitude "
                 f"({args.n_per_bin} amostras por par)",
                 fontsize=11, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.3)
    fig.tight_layout()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"[ok] {args.out}")


if __name__ == "__main__":
    main()
