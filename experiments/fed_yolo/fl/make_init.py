#!/usr/bin/env python3
"""Cria yolov8n_auair_init.pt — YOLOv8n com head adaptado às 8 classes do AU-AIR.

Faz isso treinando por 1 época em 1 única imagem (~5s), apenas para forçar
Ultralytics a redimensionar o head de 80 (COCO) para 8 (AU-AIR). Após este
checkpoint estar pronto, clientes/servidor FL podem carregar e fazer
`load_state_dict` mutuamente sem size mismatch.
"""
import os
import time
from pathlib import Path
from ultralytics import YOLO

FED = Path(os.environ.get("FED", Path(__file__).resolve().parents[1]))


def main():
    out = FED / "yolov8n_auair_init.pt"
    if out.exists():
        print(f"[skip] {out} já existe")
        return
    # remove cache p/ não pegar split inteiro
    for c in (FED / "data/auair").glob("*.cache"):
        c.unlink()
    t0 = time.time()
    m = YOLO("yolov8n.pt")
    m.train(
        data=str(FED / "data/auair/auair_warmup.yaml"),
        epochs=1, batch=1, imgsz=320, device=0,
        verbose=False, plots=False, save=False, val=False, patience=0,
        project=str(FED / "runs/fl_work"),
        name="init_warmup", exist_ok=True,
    )
    m.save(str(out))
    print(f"[ok] {out.name} em {time.time()-t0:.1f}s ({out.stat().st_size/1024/1024:.1f} MB)")


if __name__ == "__main__":
    main()
