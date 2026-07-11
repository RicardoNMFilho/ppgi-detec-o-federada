#!/usr/bin/env python3
"""Particionador 'natural' para VisDrone-DET: usa o ID de sequência embutido no
nome do arquivo (`<SEQ>_<FRAME>_<TYPE>_<ID>.jpg`) como proxy de cliente.

Cada cliente recebe um conjunto de sequências inteiras. Como cada sequência:
  - foi capturada por uma câmera/drone específico (resolução costuma ser constante);
  - corresponde a uma única cena (rodovia, mercado, etc — distribuição de classes);
  - tem duração variável (de poucos a centenas de quadros);

esse esquema captura simultaneamente label, feature, quality e quantity skew
de forma *natural*, sem precisar de Dirichlet sintético.

Três estratégias suportadas:
  - random:   sequências distribuídas aleatoriamente entre clientes
  - balanced: minimiza variância de nº de imagens via algoritmo guloso (LPT)
  - by-res:   agrupa por resolução (cada cluster de resolução vira um cliente, se K cobrir)

Uso:
    python natural.py --labels-dir <yolo_labels> --images-dir <visdrone_imgs> \\
        --n-clients 10 --strategy random --seed 0 --out partition.json
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

FILENAME_RE = re.compile(r"^(\d{7})_(\d{5})_([dv])_(\d{7})\.")


def parse_filename(name: str):
    """Retorna (seq_id, frame_id, type, img_id) ou None."""
    m = FILENAME_RE.match(name)
    if not m:
        return None
    return m.group(1), int(m.group(2)), m.group(3), int(m.group(4))


def dominant_class(label_path: Path):
    text = label_path.read_text().strip()
    if not text:
        return None
    counts = Counter()
    for line in text.splitlines():
        parts = line.split()
        if parts:
            try:
                counts[int(parts[0])] += 1
            except ValueError:
                continue
    return counts.most_common(1)[0][0] if counts else None


def collect_sequences(labels_dir: Path, images_dir: Path):
    """Por sequência: lista de img_ids, nº de imagens, resoluções, classes."""
    seqs = defaultdict(lambda: {"images": [], "resolutions": Counter(), "classes": Counter()})
    label_files = sorted(labels_dir.glob("*.txt"))
    for lf in tqdm(label_files, desc="lendo sequências"):
        parsed = parse_filename(lf.name)
        if not parsed:
            continue
        seq = parsed[0]
        seqs[seq]["images"].append(lf.stem)
        # resolução: lê a imagem correspondente
        img_path = images_dir / (lf.stem + ".jpg")
        if img_path.exists():
            with Image.open(img_path) as im:
                seqs[seq]["resolutions"][im.size] += 1
        # classe dominante
        c = dominant_class(lf)
        if c is not None:
            seqs[seq]["classes"][c] += 1
    return seqs


def partition_random(seqs, n_clients, seed):
    rng = np.random.default_rng(seed)
    seq_ids = list(seqs.keys())
    rng.shuffle(seq_ids)
    client_seqs = {k: [] for k in range(n_clients)}
    for i, s in enumerate(seq_ids):
        client_seqs[i % n_clients].append(s)
    return client_seqs


def partition_balanced(seqs, n_clients, seed):
    """LPT (Longest Processing Time): ordena sequências por nº de imgs desc,
    aloca cada sequência ao cliente com menor carga atual."""
    rng = np.random.default_rng(seed)
    # tie-break aleatório
    ordered = sorted(seqs.keys(),
                    key=lambda s: (-len(seqs[s]["images"]), rng.random()))
    client_seqs = {k: [] for k in range(n_clients)}
    loads = np.zeros(n_clients, dtype=int)
    for s in ordered:
        k = int(np.argmin(loads))
        client_seqs[k].append(s)
        loads[k] += len(seqs[s]["images"])
    return client_seqs


def partition_by_res(seqs, n_clients, seed):
    """Agrupa sequências pela resolução *predominante*. Mapeia até n_clients
    grupos; sequências sobrando vão para o cliente com menor carga."""
    rng = np.random.default_rng(seed)
    # resolução predominante de cada sequência
    seq_res = {s: max(v["resolutions"], key=v["resolutions"].get) for s, v in seqs.items()
              if v["resolutions"]}
    # agrupa por resolução
    by_res = defaultdict(list)
    for s, r in seq_res.items():
        by_res[r].append(s)
    # ordena resoluções por volume (sequências mais comuns primeiro)
    res_order = sorted(by_res.keys(), key=lambda r: -len(by_res[r]))
    client_seqs = {k: [] for k in range(n_clients)}
    # primeiras n_clients resoluções → 1 cliente cada (até onde der)
    for k, r in enumerate(res_order[:n_clients]):
        client_seqs[k] = list(by_res[r])
    # resoluções restantes → distribuir nos clientes com menor carga
    if len(res_order) > n_clients:
        loads = np.array([sum(len(seqs[s]["images"]) for s in client_seqs[k])
                         for k in range(n_clients)])
        for r in res_order[n_clients:]:
            for s in by_res[r]:
                k = int(np.argmin(loads))
                client_seqs[k].append(s)
                loads[k] += len(seqs[s]["images"])
    return client_seqs


def build_stats(client_seqs, seqs, n_classes):
    """Estatísticas: nº imgs/cliente, classes/cliente, resoluções/cliente."""
    out = {}
    for k, sids in client_seqs.items():
        n_imgs = sum(len(seqs[s]["images"]) for s in sids)
        c_counts = Counter()
        r_counts = Counter()
        for s in sids:
            c_counts.update(seqs[s]["classes"])
            r_counts.update(seqs[s]["resolutions"])
        out[k] = {
            "n_sequences": len(sids),
            "n_images": n_imgs,
            "sequences": sids,
            "class_counts": {int(c): int(n) for c, n in c_counts.items()},
            "resolutions": {f"{r[0]}x{r[1]}": int(n) for r, n in r_counts.items()},
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-dir", required=True, type=Path)
    ap.add_argument("--images-dir", required=True, type=Path)
    ap.add_argument("--n-clients", type=int, default=10)
    ap.add_argument("--strategy", choices=["random", "balanced", "by-res"], default="random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-classes", type=int, default=10)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    print(f"[1/3] coletando sequências em {args.labels_dir} ...")
    seqs = collect_sequences(args.labels_dir, args.images_dir)
    print(f"      {len(seqs)} sequências, {sum(len(v['images']) for v in seqs.values())} imagens")

    print(f"[2/3] partição '{args.strategy}', K={args.n_clients}, seed={args.seed} ...")
    if args.strategy == "random":
        client_seqs = partition_random(seqs, args.n_clients, args.seed)
    elif args.strategy == "balanced":
        client_seqs = partition_balanced(seqs, args.n_clients, args.seed)
    else:
        client_seqs = partition_by_res(seqs, args.n_clients, args.seed)

    print(f"[3/3] estatísticas e salvamento ...")
    stats = build_stats(client_seqs, seqs, args.n_classes)
    out = {
        "config": {
            "strategy": args.strategy,
            "labels_dir": str(args.labels_dir),
            "n_clients": args.n_clients,
            "seed": args.seed,
            "n_classes": args.n_classes,
            "n_sequences_total": len(seqs),
            "n_images_total": sum(len(v["images"]) for v in seqs.values()),
        },
        "stats": {str(k): v for k, v in stats.items()},
    }
    args.out.write_text(json.dumps(out, indent=2))
    print(f"[ok] partição salva em {args.out}")
    sizes = [stats[k]["n_images"] for k in stats]
    seqs_per_client = [stats[k]["n_sequences"] for k in stats]
    print(f"      imagens/cliente: min={min(sizes)} max={max(sizes)} média={sum(sizes)//len(sizes)}")
    print(f"      sequências/cliente: min={min(seqs_per_client)} max={max(seqs_per_client)}")


if __name__ == "__main__":
    main()
