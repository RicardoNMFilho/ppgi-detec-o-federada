#!/usr/bin/env python3
"""Converte anotações AU-AIR (JSON) para formato YOLO (Ultralytics).

AU-AIR bbox: {top, left, height, width} em coords absolutas de pixel
YOLO bbox  : <class> <xc_norm> <yc_norm> <w_norm> <h_norm>

Classes AU-AIR (0-indexed, já compatível):
    0 Human  1 Car  2 Truck  3 Van  4 Motorbike  5 Bicycle  6 Bus  7 Trailer

Cada frame vira um arquivo de label YOLO em --labels-dir.
Em paralelo, escreve `frame_telemetry.csv` com a telemetria por frame
para uso pelo particionador (altitude, GPS, IMU, velocidade).

Uso:
    python auair2yolo.py \\
        --annotations annotations.json \\
        --labels-dir labels/ \\
        --telemetry-csv frame_telemetry.csv
"""
import argparse
import csv
import json
from pathlib import Path

from tqdm import tqdm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True, type=Path)
    ap.add_argument("--labels-dir", required=True, type=Path)
    ap.add_argument("--telemetry-csv", required=True, type=Path)
    args = ap.parse_args()

    data = json.loads(args.annotations.read_text())
    annotations = data["annotations"]
    categories = data["categories"]
    print(f"  AU-AIR: {len(annotations)} frames, {len(categories)} classes")
    print(f"  classes: {categories}")

    args.labels_dir.mkdir(parents=True, exist_ok=True)
    n_boxes = 0
    n_dropped = 0

    csv_f = args.telemetry_csv.open("w", newline="")
    writer = csv.writer(csv_f)
    writer.writerow([
        "image_name", "n_boxes", "altitude_mm", "altitude_m",
        "latitude", "longitude",
        "linear_x", "linear_y", "linear_z",
        "angle_phi", "angle_theta", "angle_psi",
        "year", "month", "day", "hour", "min", "sec",
    ])

    for ann in tqdm(annotations, desc="convertendo"):
        img_name = ann["image_name"]
        # AU-AIR tem typo: "image_width:" (com dois pontos)
        W = ann.get("image_width:", ann.get("image_width", 1920))
        H = ann.get("image_height", 1080)

        # Linhas YOLO
        lines = []
        for box in ann["bbox"]:
            cls = box["class"]
            x_c = (box["left"] + box["width"] / 2) / W
            y_c = (box["top"] + box["height"] / 2) / H
            wn = box["width"] / W
            hn = box["height"] / H
            # filtro defensivo: bbox dentro [0,1]
            if not (0 <= x_c <= 1 and 0 <= y_c <= 1 and 0 < wn <= 1 and 0 < hn <= 1):
                n_dropped += 1
                continue
            lines.append(f"{cls} {x_c:.6f} {y_c:.6f} {wn:.6f} {hn:.6f}")
            n_boxes += 1

        # label file (mesmo basename da imagem, .txt)
        stem = Path(img_name).stem
        (args.labels_dir / (stem + ".txt")).write_text("\n".join(lines) + "\n")

        # CSV linha
        t = ann.get("time", {})
        writer.writerow([
            img_name, len(ann["bbox"]),
            ann.get("altitude"), (ann.get("altitude") or 0) / 1000,
            ann.get("latitude"), ann.get("longtitude"),  # typo no JSON original
            ann.get("linear_x"), ann.get("linear_y"), ann.get("linear_z"),
            ann.get("angle_phi"), ann.get("angle_theta"), ann.get("angle_psi"),
            t.get("year"), t.get("month"), t.get("day"),
            t.get("hour"), t.get("min"), t.get("sec"),
        ])

    csv_f.close()
    print(f"[ok] {n_boxes} boxes, {n_dropped} descartados (fora de [0,1])")
    print(f"[ok] telemetria em {args.telemetry_csv}")


if __name__ == "__main__":
    main()
