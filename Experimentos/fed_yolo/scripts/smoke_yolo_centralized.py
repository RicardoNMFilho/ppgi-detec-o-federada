#!/usr/bin/env python3
"""Smoke test centralizado YOLOv8n em AU-AIR — valida pipeline antes de FL.

1 época sobre 50 imgs (train) / 50 imgs (val), batch pequeno.
Sucesso: treino completa sem crash + mAP@0.5 inicial > 0.
"""
import sys
from pathlib import Path
from ultralytics import YOLO

FED = Path("/home/ricardo/Documents/ppgi/Experimentos/fed_yolo")
DATA_YAML = FED / "data/auair/auair_smoke.yaml"

def main():
    print(f"[1/3] carregando YOLOv8n (pretrained COCO)...")
    model = YOLO("yolov8n.pt")  # download automático na 1ª vez

    print(f"[2/3] treinando 1 época em {DATA_YAML.name}...")
    results = model.train(
        data=str(DATA_YAML),
        epochs=1,
        imgsz=640,
        batch=8,
        device=0,                    # GPU 0
        project=str(FED / "runs"),
        name="smoke_auair",
        exist_ok=True,
        verbose=True,
        plots=False,
    )
    print(f"[3/3] avaliando no val split...")
    metrics = model.val(data=str(DATA_YAML), device=0, plots=False)
    print(f"\n=== SMOKE TEST RESULT ===")
    print(f"  mAP@0.5      : {metrics.box.map50:.4f}")
    print(f"  mAP@0.5:0.95 : {metrics.box.map:.4f}")
    print(f"  precision    : {metrics.box.mp:.4f}")
    print(f"  recall       : {metrics.box.mr:.4f}")

    if metrics.box.map50 > 0:
        print("\n[ok] Pipeline funcional: labels lidos, treino executou, val produziu mAP.")
        return 0
    else:
        print("\n[fail] mAP=0 — possível bug no conversor de labels.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
