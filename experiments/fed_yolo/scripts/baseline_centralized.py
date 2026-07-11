#!/usr/bin/env python3
"""Baseline centralizado YOLOv8n em AU-AIR.

Treina por N épocas no split 80/20 e produz mAP@0,5 / mAP@0,5:0,95 de referência.
Esse número é o teto que qualquer FedAvg deve buscar aproximar.
"""
import argparse
import sys
from pathlib import Path
from ultralytics import YOLO

FED = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/experiments/fed_yolo")
DATA_YAML = FED / "data/auair/auair.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--name", default="baseline_auair")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=0,
                    help="Early stop: épocas sem melhoria antes de parar (0 = sem early stop)")
    args = ap.parse_args()

    print(f"[1/2] treinando YOLOv8n por {args.epochs} épocas (batch={args.batch}, imgsz={args.imgsz})")
    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        seed=args.seed,
        patience=args.patience,
        project=str(FED / "runs"),
        name=args.name,
        exist_ok=True,
        plots=True,
        verbose=True,
        save=True,
    )

    best = FED / "runs" / args.name / "weights" / "best.pt"
    model_best = YOLO(str(best))

    print(f"[2/3] avaliando no VAL (best.pt)...")
    m_val = model_best.val(data=str(DATA_YAML), split="val", device=0, plots=False)

    print(f"[3/3] avaliando no TEST (best.pt) — split nunca visto...")
    m_test = model_best.val(data=str(DATA_YAML), split="test", device=0, plots=False)

    print(f"\n=== BASELINE CENTRALIZADO — AU-AIR ===")
    print(f"  Épocas       : {args.epochs}")
    print(f"  Batch        : {args.batch}")
    print(f"  Img size     : {args.imgsz}")
    print(f"  {'split':<8} {'mAP@0.5':>10} {'mAP@0.5:0.95':>14} {'precision':>11} {'recall':>9}")
    print(f"  {'val':<8} {m_val.box.map50:>10.4f} {m_val.box.map:>14.4f} {m_val.box.mp:>11.4f} {m_val.box.mr:>9.4f}")
    print(f"  {'test':<8} {m_test.box.map50:>10.4f} {m_test.box.map:>14.4f} {m_test.box.mp:>11.4f} {m_test.box.mr:>9.4f}")
    print(f"\nArtefatos em: {FED / 'runs' / args.name}")


if __name__ == "__main__":
    main()
