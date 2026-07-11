#!/usr/bin/env python3
"""Converte anotações VisDrone-DET para o formato YOLO (Ultralytics).

Formato VisDrone: `<bbox_left>,<bbox_top>,<bbox_w>,<bbox_h>,<score>,<class>,<truncation>,<occlusion>`
Formato YOLO   : `<class> <xc_norm> <yc_norm> <w_norm> <h_norm>`

Mapeamento de classes (VisDrone 1-indexed -> YOLO 0-indexed):
    1  pedestrian       -> 0
    2  people           -> 1
    3  bicycle          -> 2
    4  car              -> 3
    5  van              -> 4
    6  truck            -> 5
    7  tricycle         -> 6
    8  awning-tricycle  -> 7
    9  bus              -> 8
    10 motor            -> 9
    0  ignored          -> descartado
    11 others           -> descartado

Uso:
    python visdrone2yolo.py /path/to/VisDrone2019-DET-train
"""
import argparse
import sys
from pathlib import Path

from PIL import Image
from tqdm import tqdm


def convert_dir(split_dir: Path):
    img_dir = split_dir / "images"
    ann_dir = split_dir / "annotations"
    out_dir = split_dir / "labels"
    out_dir.mkdir(exist_ok=True)

    ann_files = sorted(ann_dir.glob("*.txt"))
    if not ann_files:
        print(f"[skip] {split_dir.name}: sem annotations/*.txt", file=sys.stderr)
        return

    n_imgs = 0
    n_boxes = 0
    n_dropped = 0
    for ann_path in tqdm(ann_files, desc=split_dir.name):
        img_path = img_dir / (ann_path.stem + ".jpg")
        if not img_path.exists():
            continue
        with Image.open(img_path) as im:
            W, H = im.size

        out_lines = []
        for line in ann_path.read_text().splitlines():
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            x, y, w, h, _score, cls = (int(p) for p in parts[:6])
            if cls == 0 or cls == 11:
                n_dropped += 1
                continue
            yolo_cls = cls - 1
            xc = (x + w / 2) / W
            yc = (y + h / 2) / H
            wn = w / W
            hn = h / H
            out_lines.append(f"{yolo_cls} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
            n_boxes += 1

        (out_dir / (ann_path.stem + ".txt")).write_text("\n".join(out_lines) + "\n")
        n_imgs += 1

    print(f"[ok] {split_dir.name}: {n_imgs} imagens, {n_boxes} boxes, {n_dropped} descartados (ignored/others)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split_dirs", nargs="+", help="diretórios de splits VisDrone (com images/ e annotations/)")
    args = ap.parse_args()
    for d in args.split_dirs:
        convert_dir(Path(d))


if __name__ == "__main__":
    main()
