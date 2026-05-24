#!/usr/bin/env python3
"""Compara visualmente Dirichlet × altitude no espaço de features.

Para cada amostra, calcula o backbone-embedding (mesma extração da viz anterior)
e plota dois t-SNE lado a lado, colorindo cada ponto pelo seu cliente (k0..k4)
em cada estratégia:

  esquerda  → cor = cliente sob Dirichlet $\\alpha{=}0{,}5$ K=5 (label-skew)
  direita   → cor = cliente sob altitude_quantile K=5 (feature-skew real)

Interpretação esperada:
  - Dirichlet : cores misturadas no espaço de features (clientes recebem todas
                as altitudes, mas com classes desbalanceadas)
  - Altitude  : cores formam clusters espaciais distintos (clientes vivem em
                sub-regiões disjuntas do embedding)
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
from tqdm import tqdm

FED = Path("/home/ricardo/Documents/ppgi/Experimentos/fed_yolo")


def load_image_tensor(img_path: Path, imgsz: int = 640):
    img = Image.open(img_path).convert("RGB").resize((imgsz, imgsz))
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    return torch.from_numpy(arr).unsqueeze(0)


def load_partition_assignments(partition_json: Path):
    """Retorna {stem -> client_id}."""
    data = json.loads(partition_json.read_text())
    out = {}
    if "client_images" in data:  # dirichlet
        for k, imgs in data["client_images"].items():
            for stem in imgs:
                out[stem] = int(k)
    elif "stats" in data:  # altitude / natural
        for k, s in data["stats"].items():
            for img in s.get("images", []):
                out[Path(img).stem] = int(k)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights",
                    default="runs/baseline_auair_50ep/weights/best.pt")
    ap.add_argument("--dirichlet",
                    default="partitioning/results/auair_dirichlet_K5_alpha0.5_s0.json")
    ap.add_argument("--altitude",
                    default="partitioning/results/auair_altitude_quantile_K5.json")
    ap.add_argument("--n-samples", type=int, default=300,
                    help="amostras totais (estratificadas por par cliente_alt × cliente_dir)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path,
                    default=FED / "runs/feature_viz/tsne_partition_compare.png")
    args = ap.parse_args()

    rng = random.Random(args.seed)

    print(f"[1/4] carregando atribuições das duas partições...")
    dir_assign = load_partition_assignments(FED / args.dirichlet)
    alt_assign = load_partition_assignments(FED / args.altitude)
    print(f"      dirichlet: {len(dir_assign)} stems atribuídos")
    print(f"      altitude:  {len(alt_assign)} stems atribuídos")

    # interseção: stems presentes em AMBAS as partições
    common = sorted(set(dir_assign) & set(alt_assign))
    print(f"      interseção: {len(common)} stems")
    rng.shuffle(common)
    selected = common[:args.n_samples]

    print(f"[2/4] extraindo features do backbone ({args.weights})...")
    from ultralytics import YOLO
    model = YOLO(str(FED / args.weights))
    model.model.eval().to(args.device)

    feats = []
    metadata = []
    img_dir = FED / "data/auair/images"
    with torch.no_grad():
        for stem in tqdm(selected, desc="extraindo"):
            img_path = img_dir / f"{stem}.jpg"
            if not img_path.exists():
                continue
            x = load_image_tensor(img_path, args.imgsz).to(args.device)
            h = x
            for layer in model.model.model[:10]:
                h = layer(h)
            feat = h.mean(dim=[2, 3]).cpu().numpy().squeeze()
            feats.append(feat)
            metadata.append({
                "stem": stem,
                "dir_client": dir_assign[stem],
                "alt_client": alt_assign[stem],
            })
    feats = np.stack(feats)
    print(f"      features shape: {feats.shape}")

    print(f"[3/4] t-SNE ...")
    from sklearn.manifold import TSNE
    emb = TSNE(n_components=2, random_state=args.seed,
              perplexity=min(30, len(feats)//4)).fit_transform(feats)

    print(f"[4/4] plotando comparação...")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    cmap = plt.get_cmap("tab10")

    n_clients = 5
    for ax, key, title in [
        (ax1, "dir_client", "Partição Dirichlet $\\alpha{=}0{,}5$, K=5 (label-skew sintético)"),
        (ax2, "alt_client", "Partição altitude-quantile K=5 (feature-skew real)"),
    ]:
        for k in range(n_clients):
            mask = np.array([m[key] == k for m in metadata])
            if not mask.any():
                continue
            pts = emb[mask]
            ax.scatter(pts[:, 0], pts[:, 1], color=cmap(k), s=35,
                       edgecolor="black", linewidth=0.4, alpha=0.78,
                       label=f"k{k}")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("t-SNE dim 1")
        ax.grid(True, linestyle=":", alpha=0.3)
        ax.legend(title="Cliente", fontsize=8, loc="upper right", frameon=True)
    ax1.set_ylabel("t-SNE dim 2")

    fig.suptitle(f"Mesmo espaço de features ({len(metadata)} amostras) — clientes assinados por estratégias diferentes",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"[ok] {args.out}")


if __name__ == "__main__":
    main()
