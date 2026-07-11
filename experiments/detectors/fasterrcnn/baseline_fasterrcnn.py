#!/usr/bin/env python3
"""Baseline centralizado Faster R-CNN R50-FPN em AU-AIR.

Treina por N épocas no split 70/15/15 (mesmo do YOLO baseline) e produz
mAP@0,5 / mAP@0,5:0,95 de referência. Esse número é o teto centralizado
da arquitetura Faster R-CNN para comparação direta com o YOLOv8n
(0,365 mAP@0,5).

Detalhes:
  - Modelo: fasterrcnn_resnet50_fpn pretrained COCO, fine-tune p/ 8 classes
  - Batch 2 (limite de 6 GB VRAM), SGD lr 0,005 mom 0,9, wd 0,0005
  - LR schedule: StepLR milestones [30, 45] (decay 0,1)
  - 50 épocas (igual ao YOLO baseline)
  - mAP via torchmetrics.detection.MeanAveragePrecision (pycocotools)
"""
import argparse
import csv
import json
import time
from pathlib import Path
from typing import Tuple

import torch
import torch.utils.data
import torchvision
from torch.optim.lr_scheduler import MultiStepLR
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF
from PIL import Image

import os
FED = Path(os.environ.get("FED", Path(__file__).resolve().parents[1]))
DATA_DIR = FED / "data/auair"
LABELS_DIR = DATA_DIR / "labels"
IMAGES_DIR = DATA_DIR / "images"

CLASSES = ["Human", "Car", "Truck", "Van", "Motorbike", "Bicycle", "Bus", "Trailer"]
NUM_CLASSES = len(CLASSES) + 1  # +1 background


class AuAirDataset(torch.utils.data.Dataset):
    """Lê listas .txt e converte rótulos YOLO (cx,cy,w,h norm) → (x1,y1,x2,y2) abs.

    O índice de classe é +1-deslocado pois 0 = background no Faster R-CNN.
    """

    def __init__(self, split_file: Path):
        with split_file.open() as f:
            self.paths = [Path(ln.strip()) for ln in f if ln.strip()]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx) -> Tuple[torch.Tensor, dict]:
        img_path = self.paths[idx]
        if not img_path.is_absolute():
            img_path = IMAGES_DIR / img_path
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        tensor = TF.to_tensor(img)

        label_path = LABELS_DIR / (img_path.stem + ".txt")
        boxes, labels = [], []
        if label_path.exists():
            for ln in label_path.read_text().splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                parts = ln.split()
                cls = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:5])
                x1 = max(0.0, (cx - bw / 2) * w)
                y1 = max(0.0, (cy - bh / 2) * h)
                x2 = min(float(w), (cx + bw / 2) * w)
                y2 = min(float(h), (cy + bh / 2) * h)
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])
                    labels.append(cls + 1)  # +1 (0 = background)
        if boxes:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.int64)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([idx], dtype=torch.int64),
        }
        return tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))


def build_model(num_classes: int):
    weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)
    in_feats = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feats, num_classes)
    return model


def train_one_epoch(model, loader, optimizer, device, epoch: int, log_every: int = 200):
    model.train()
    t0 = time.time()
    n = len(loader)
    losses_acc = 0.0
    for i, (images, targets) in enumerate(loader):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        # FasterRCNN exige pelo menos uma box. Pula batches totalmente vazios.
        if all(t["boxes"].numel() == 0 for t in targets):
            continue
        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        losses_acc += float(loss.item())
        if (i + 1) % log_every == 0:
            ips = (i + 1) / (time.time() - t0)
            avg = losses_acc / (i + 1)
            print(f"  [ep {epoch}] iter {i+1}/{n}  loss={avg:.4f}  {ips:.2f} it/s")
    return losses_acc / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    metric = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
    for images, targets in loader:
        images = [img.to(device) for img in images]
        preds = model(images)
        preds_cpu = [{k: v.detach().cpu() for k, v in p.items()} for p in preds]
        targets_cpu = [{"boxes": t["boxes"], "labels": t["labels"]} for t in targets]
        metric.update(preds_cpu, targets_cpu)
    return metric.compute()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight-decay", type=float, default=0.0005)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--name", default="baseline_fasterrcnn_50ep")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    out_dir = FED / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = out_dir / "weights"
    weights_dir.mkdir(exist_ok=True)

    print(f"[1/4] carregando datasets (split 70/15/15)...")
    ds_train = AuAirDataset(DATA_DIR / "train.txt")
    ds_val = AuAirDataset(DATA_DIR / "val.txt")
    ds_test = AuAirDataset(DATA_DIR / "test.txt")
    print(f"      train={len(ds_train)}  val={len(ds_val)}  test={len(ds_test)}")

    train_loader = torch.utils.data.DataLoader(
        ds_train, batch_size=args.batch, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True,
    )
    val_loader = torch.utils.data.DataLoader(
        ds_val, batch_size=args.batch, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True,
    )
    test_loader = torch.utils.data.DataLoader(
        ds_test, batch_size=args.batch, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True,
    )

    print(f"[2/4] construindo Faster R-CNN R50-FPN (COCO pretrained, {NUM_CLASSES} classes)...")
    model = build_model(NUM_CLASSES).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"      parameters: {n_params/1e6:.1f}M")

    optim = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay,
    )
    sched = MultiStepLR(optim, milestones=[30, 45], gamma=0.1)

    metrics_csv = out_dir / "results.csv"
    with metrics_csv.open("w", newline="") as f:
        csv.writer(f).writerow(
            ["epoch", "time", "train_loss", "val_mAP50", "val_mAP5095", "lr"]
        )

    best_map50 = 0.0
    print(f"[3/4] treinando por {args.epochs} épocas...")
    t_global = time.time()
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        avg_loss = train_one_epoch(model, train_loader, optim, device, ep)
        ep_train_time = time.time() - t0

        print(f"  [ep {ep}] validando ...")
        val_metrics = evaluate(model, val_loader, device)
        map50 = float(val_metrics["map_50"].item())
        map5095 = float(val_metrics["map"].item())
        cur_lr = optim.param_groups[0]["lr"]
        print(f"  [ep {ep}] loss={avg_loss:.4f}  val_mAP@0.5={map50:.4f}  "
              f"val_mAP@0.5:0.95={map5095:.4f}  lr={cur_lr:.5f}  "
              f"({ep_train_time/60:.1f} min)")

        with metrics_csv.open("a", newline="") as f:
            csv.writer(f).writerow([ep, time.time() - t_global, f"{avg_loss:.5f}",
                                    f"{map50:.5f}", f"{map5095:.5f}", f"{cur_lr:.6f}"])

        torch.save(model.state_dict(), weights_dir / "last.pt")
        if map50 > best_map50:
            best_map50 = map50
            torch.save(model.state_dict(), weights_dir / "best.pt")
            print(f"      ✓ best (val_mAP@0.5={best_map50:.4f}) salvo")
        sched.step()

    print(f"[4/4] avaliação final no TEST (best.pt)...")
    model.load_state_dict(torch.load(weights_dir / "best.pt", map_location=device))
    test_metrics = evaluate(model, test_loader, device)
    final = {
        "test_mAP_50": float(test_metrics["map_50"].item()),
        "test_mAP": float(test_metrics["map"].item()),
        "test_mAP_50_per_class": {
            CLASSES[i]: float(test_metrics["map_per_class"][i].item())
            if i < len(test_metrics.get("map_per_class", [])) else None
            for i in range(len(CLASSES))
        },
        "best_val_mAP_50": best_map50,
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": args.lr,
        "seed": args.seed,
    }
    (out_dir / "test_metrics.json").write_text(json.dumps(final, indent=2))
    print(f"\n=== RESULTADO FINAL ===")
    print(f"  test mAP@0.5      = {final['test_mAP_50']:.4f}")
    print(f"  test mAP@0.5:0.95 = {final['test_mAP']:.4f}")
    print(f"  best val mAP@0.5  = {best_map50:.4f}")
    print(f"  saved: {weights_dir / 'best.pt'}")
    print(f"  json:  {out_dir / 'test_metrics.json'}")


if __name__ == "__main__":
    main()
