#!/usr/bin/env python3
"""Cria estrutura de arquivos por cliente a partir de uma partição JSON.

Para cada cliente k, gera:
    fl/partitions/<exp>/client_<k>/train.txt   (lista de paths absolutos)
    fl/partitions/<exp>/client_<k>/data.yaml   (Ultralytics config; val/test compartilhados)

Aceita partições da família AU-AIR (stats[k].images), VisDrone Dirichlet
(client_images[k]) e AU-AIR Dirichlet (mesmo formato).

Uso:
    python prepare_partition.py \\
        --partition ../partitioning/results/auair_altitude_quantile_K5.json \\
        --dataset auair --exp altitude_K5
"""
import argparse
import json
import os
from pathlib import Path

FED = Path(os.environ.get("FED", Path(__file__).resolve().parents[1]))
EXP_ROOT = Path(os.environ.get("EXP_ROOT", Path(__file__).resolve().parents[2]))

AUAIR_NAMES = {0:"Human",1:"Car",2:"Truck",3:"Van",4:"Motorbike",5:"Bicycle",6:"Bus",7:"Trailer"}
VISDRONE_NAMES = {0:"pedestrian",1:"people",2:"bicycle",3:"car",4:"van",5:"truck",
                  6:"tricycle",7:"awning-tricycle",8:"bus",9:"motor"}


def extract_clients(data):
    """Retorna {client_id (str) -> list of image basenames}. Suporta 3 esquemas."""
    if "client_images" in data:
        # dirichlet.py: {client_id: [stem,...]}
        return {k: list(v) for k, v in data["client_images"].items()}
    if "stats" in data:
        # natural / altitude: stats[k].images é list de img_name OU stem
        out = {}
        for k_str, s in data["stats"].items():
            if isinstance(s, dict) and "images" in s:
                out[k_str] = [Path(x).stem for x in s["images"]]
        if out:
            return out
    raise ValueError("schema desconhecido (sem client_images nem stats[k].images)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partition", required=True, type=Path)
    ap.add_argument("--dataset", required=True, choices=["auair", "visdrone"])
    ap.add_argument("--exp", required=True,
                    help="nome do experimento, vira pasta em fl/partitions/<exp>/")
    args = ap.parse_args()

    data = json.loads(args.partition.read_text())
    clients = extract_clients(data)
    n_clients = len(clients)

    if args.dataset == "auair":
        img_dir = EXP_ROOT / "data/auair/images"
        names = AUAIR_NAMES
        ext = ".jpg"
        train_txt_global = EXP_ROOT / "data/auair/train.txt"
        val_txt = (EXP_ROOT / "data/auair/val.txt").resolve()
        test_txt = (EXP_ROOT / "data/auair/test.txt").resolve()
    else:
        img_dir = EXP_ROOT / "data/visdrone/VisDrone2019-DET-train/images"
        names = VISDRONE_NAMES
        ext = ".jpg"
        train_txt_global = None
        val_txt = (EXP_ROOT / "data/visdrone/VisDrone2019-DET-val/val.txt").resolve()
        test_txt = None

    # Filtro: clientes só recebem imagens do split TRAIN (sem leak val/test)
    train_set = None
    if train_txt_global and train_txt_global.exists():
        train_set = {Path(p.strip()).stem for p in train_txt_global.read_text().splitlines() if p.strip()}
        print(f"  train set tem {len(train_set)} stems (filtro vai aplicar)")

    out_root = FED / "fl/partitions" / args.exp
    out_root.mkdir(parents=True, exist_ok=True)

    summary = []
    for k_str in sorted(clients, key=lambda s: int(s)):
        k = int(k_str)
        stems = clients[k_str]
        # paths absolutos das imagens existentes E que estão no split TRAIN
        paths = []
        for stem in stems:
            if train_set is not None and stem not in train_set:
                continue
            p = img_dir / f"{stem}{ext}"
            if p.exists():
                paths.append(str(p.resolve()))
        if not paths:
            print(f"[skip] client {k}: sem imagens encontradas")
            continue
        client_dir = out_root / f"client_{k}"
        client_dir.mkdir(exist_ok=True)
        train_txt = client_dir / "train.txt"
        train_txt.write_text("\n".join(paths))
        # data.yaml
        names_block = "\n".join(f"  {i}: {n}" for i, n in names.items())
        val_line = f"val:   {val_txt}\n"
        test_line = f"test:  {test_txt}\n" if test_txt else ""
        yaml = (
            f"# Cliente {k} — {args.exp}\n"
            f"path: {client_dir.resolve()}\n"
            f"train: {train_txt.resolve()}\n"
            f"{val_line}{test_line}"
            f"names:\n{names_block}\n"
        )
        (client_dir / "data.yaml").write_text(yaml)
        summary.append((k, len(paths)))

    # imprime sumário
    print(f"partição '{args.exp}' criada em {out_root}")
    print(f"  {n_clients} clientes configurados:")
    for k, n in summary:
        print(f"    client_{k}: {n} imagens")


if __name__ == "__main__":
    main()
