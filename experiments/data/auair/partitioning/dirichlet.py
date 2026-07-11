#!/usr/bin/env python3
"""Particionador Dirichlet para datasets YOLO de detecção (multi-label por imagem).

Estratégia: cada imagem é atribuída a um cliente com base em sua **classe dominante**
(a classe com mais bounding boxes na imagem). Isso reduz o problema multi-label ao
caso uni-label que o algoritmo de Dirichlet do NIID-Bench original trata.

Para cada classe c, a proporção destinada ao cliente k é amostrada como
    q_k^c ~ Dirichlet(alpha)
com alpha controlando a severidade do label-skew. alpha pequeno (e.g. 0.1) -> severo;
alpha grande -> próximo do IID.

Uso:
    python dirichlet.py \\
        --labels-dir /path/to/yolo/labels \\
        --n-clients 10 --alpha 0.5 --seed 0 \\
        --out partition.json
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm

CIFAR_LIKE_RNG = np.random.default_rng


def dominant_class(label_path: Path) -> int | None:
    """Retorna a classe com mais boxes em uma imagem YOLO. None se vazio."""
    text = label_path.read_text().strip()
    if not text:
        return None
    counts = Counter()
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            counts[int(parts[0])] += 1
        except ValueError:
            continue
    if not counts:
        return None
    return counts.most_common(1)[0][0]


def partition_dirichlet(image_classes: dict, n_clients: int, alpha: float,
                       n_classes: int, seed: int = 0) -> dict:
    """Distribui imagens entre clientes via Dirichlet por classe dominante.

    image_classes: {image_id (str): dominant_class (int)}
    Retorna: {client_id (int): [image_id, ...]}
    """
    rng = CIFAR_LIKE_RNG(seed)
    # agrupa imagens por classe dominante
    by_class = {c: [] for c in range(n_classes)}
    for img_id, c in image_classes.items():
        if c is None or c not in by_class:
            continue
        by_class[c].append(img_id)
    # embaralha dentro de cada classe (com seed)
    for c in by_class:
        rng.shuffle(by_class[c])

    # amostra a matriz Dirichlet [n_classes, n_clients]
    proportions = rng.dirichlet([alpha] * n_clients, size=n_classes)

    # distribui imagens de cada classe segundo proporções
    client_imgs = {k: [] for k in range(n_clients)}
    for c, imgs in by_class.items():
        n = len(imgs)
        # converte proporções em índices de corte
        cuts = (np.cumsum(proportions[c]) * n).astype(int)
        prev = 0
        for k in range(n_clients):
            end = cuts[k] if k < n_clients - 1 else n
            client_imgs[k].extend(imgs[prev:end])
            prev = end
    return client_imgs


def build_stats(client_imgs: dict, image_classes: dict, n_classes: int) -> dict:
    """Calcula matriz [client_id][class_id] = nº de imagens (por classe dominante)."""
    stats = {}
    for k, imgs in client_imgs.items():
        c_counts = Counter()
        for img in imgs:
            c = image_classes.get(img)
            if c is not None:
                c_counts[c] += 1
        stats[k] = {c: int(c_counts.get(c, 0)) for c in range(n_classes)}
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-dir", required=True, type=Path)
    ap.add_argument("--n-clients", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-classes", type=int, default=10)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    print(f"[1/3] lendo labels YOLO em {args.labels_dir} ...")
    label_files = sorted(args.labels_dir.glob("*.txt"))
    image_classes = {}
    for lf in tqdm(label_files, desc="extraindo classe dominante"):
        image_classes[lf.stem] = dominant_class(lf)
    n_total = len(image_classes)
    n_empty = sum(1 for v in image_classes.values() if v is None)
    print(f"      {n_total} imagens, {n_empty} sem boxes (descartadas)")

    print(f"[2/3] partição Dirichlet alpha={args.alpha}, K={args.n_clients}, seed={args.seed} ...")
    client_imgs = partition_dirichlet(
        image_classes, args.n_clients, args.alpha, args.n_classes, args.seed
    )

    print(f"[3/3] estatísticas e salvamento ...")
    stats = build_stats(client_imgs, image_classes, args.n_classes)
    out = {
        "config": {
            "labels_dir": str(args.labels_dir),
            "n_clients": args.n_clients,
            "alpha": args.alpha,
            "seed": args.seed,
            "n_classes": args.n_classes,
            "n_images_total": n_total,
            "n_images_empty": n_empty,
        },
        "client_images": {str(k): v for k, v in client_imgs.items()},
        "stats": {str(k): v for k, v in stats.items()},
    }
    args.out.write_text(json.dumps(out, indent=2))
    print(f"[ok] partição salva em {args.out}")
    # resumo
    sizes = [len(v) for v in client_imgs.values()]
    print(f"      tamanhos por cliente: min={min(sizes)}, max={max(sizes)}, "
          f"média={sum(sizes)/len(sizes):.0f}")


if __name__ == "__main__":
    main()
