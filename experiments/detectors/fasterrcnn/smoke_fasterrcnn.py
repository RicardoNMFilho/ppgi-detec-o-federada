#!/usr/bin/env python3
"""Smoke test do baseline_fasterrcnn.py — 1 ép, max 50 batches de treino +
1 forward de val. Confirma: env, VRAM, label-loading, forward, backward,
eval. Roda em < 5 min na RTX 1000 Ada.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import torch
import torch.utils.data
from baseline_fasterrcnn import (
    AuAirDataset, build_model, collate_fn, evaluate, train_one_epoch,
    DATA_DIR, NUM_CLASSES,
)

device = torch.device("cuda:0")
print("[1/4] datasets...")
ds_train = AuAirDataset(DATA_DIR / "train.txt")
ds_val = AuAirDataset(DATA_DIR / "val.txt")
print(f"  train={len(ds_train)}  val={len(ds_val)}")

# subsets pequenos
train_subset = torch.utils.data.Subset(ds_train, list(range(50 * 2)))  # 50 batches
val_subset = torch.utils.data.Subset(ds_val, list(range(40)))  # 20 batches

tl = torch.utils.data.DataLoader(train_subset, batch_size=2, shuffle=False,
                                 num_workers=2, collate_fn=collate_fn)
vl = torch.utils.data.DataLoader(val_subset, batch_size=2, shuffle=False,
                                 num_workers=2, collate_fn=collate_fn)

print("[2/4] modelo...")
model = build_model(NUM_CLASSES).to(device)
optim = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                        lr=0.005, momentum=0.9, weight_decay=0.0005)

print("[3/4] train 1 ep (50 batches)...")
t0 = time.time()
loss = train_one_epoch(model, tl, optim, device, epoch=1, log_every=20)
dt = time.time() - t0
print(f"  loss={loss:.4f}  {dt:.1f}s  ({dt/50:.2f}s/iter)")
print(f"  VRAM allocated: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")

print("[4/4] eval val (20 batches)...")
t0 = time.time()
m = evaluate(model, vl, device)
print(f"  val_mAP@0.5={float(m['map_50']):.4f}  "
      f"val_mAP@0.5:0.95={float(m['map']):.4f}  "
      f"({time.time()-t0:.1f}s)")

# Extrapolação de tempo para o full run
iters_per_epoch = len(ds_train) // 2
sec_per_iter = dt / 50
total_min = iters_per_epoch * sec_per_iter * 50 / 60
print(f"\n[estimativa full 50 ep] ~{total_min/60:.1f}h ({total_min:.0f} min)")
print(f"  baseado em {sec_per_iter:.2f}s/iter × {iters_per_epoch} iters/ep × 50 ep")
