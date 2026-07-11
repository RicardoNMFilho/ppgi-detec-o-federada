#!/usr/bin/env python3
"""Extrai embeddings YOLOv8 do AU-AIR e computa feature-skew via Wasserstein-1.

Procedimento:
  1. Carrega o checkpoint yolov8n_auair_init.pt (w_0 usado pelos clientes FL).
  2. Trunca o backbone após o SPPF (camada 9), aplica global-avg-pool e produz
     um vetor de embedding por imagem (256-dim no YOLOv8n).
  3. Roda o backbone sobre todos os frames de treino do AU-AIR (~23k) em
     batches de 64 na GPU, salvando embeddings.npy + image_stems.npy.
  4. Para cada partição (natural_bysession_K8 + dirichlet_*), agrega embeddings
     por cliente, reduz via PCA-32 (fit no conjunto global), e computa
     Wasserstein-1 média par-a-par entre clientes ao longo das 32 direções
     principais.

Saídas:
  - analysis/cache/embeddings.npy (N x 256)
  - analysis/cache/image_stems.npy (N,)
  - analysis/cache/feature_skew_w1.csv (partition, feat_w1_avg)
"""
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.decomposition import PCA
from scipy.stats import wasserstein_distance

EXP_ROOT = Path("/home/ricardo.filho/workspace/ppgi-detec-o-federada/experiments")
FED = EXP_ROOT / "fed_yolo"
CKPT = FED / "yolov8n_auair_init.pt"
LABELS_DIR = Path("/data/ricardo.filho/datasets/auair/labels")  # used only to list image stems
IMG_DIR = Path("/data/ricardo.filho/datasets/auair/images")

PARTITIONS_DIR = EXP_ROOT / "data" / "auair" / "partitions"
OUT_DIR = EXP_ROOT / "analysis" / "cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EMB_PATH = OUT_DIR / "embeddings.npy"
STEMS_PATH = OUT_DIR / "image_stems.npy"
CSV_OUT = OUT_DIR / "feature_skew_w1.csv"

# Partitions to evaluate
PARTITIONS = [
    "natural_bysession_K8",
    "dirichlet_alpha0.5_K8_s0",
    "dirichlet_alpha0.5_K8_s1",
    "dirichlet_alpha0.5_K8_s2",
    "dirichlet_alpha0.3_K8_s0",
    "dirichlet_alpha0.3_K8_s1",
    "dirichlet_alpha0.3_K8_s2",
]

IMG_SIZE = 640
BATCH = 64
PCA_DIM = 32


def load_backbone(ckpt_path):
    """Carrega o checkpoint do Ultralytics, isola backbone+SPPF (camadas 0..9)."""
    from ultralytics import YOLO
    yolo = YOLO(str(ckpt_path))
    backbone_layers = yolo.model.model[:10]  # 0..9 inclusive (SPPF)
    return backbone_layers


@torch.no_grad()
def extract_all(model, image_paths, device):
    """Roda o backbone sobre todas as imagens em batches; retorna (N, C) embeddings."""
    model.eval()
    model.to(device)

    embeddings = []
    n = len(image_paths)
    for start in range(0, n, BATCH):
        chunk = image_paths[start:start + BATCH]
        imgs = []
        for p in chunk:
            img = Image.open(p).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            imgs.append(arr.transpose(2, 0, 1))
        x = torch.from_numpy(np.stack(imgs)).to(device)
        # forward through backbone layers
        y = x
        for layer in model:
            y = layer(y)
        # y is (B, C, H, W); apply global average pool
        emb = F.adaptive_avg_pool2d(y, 1).flatten(1)  # (B, C)
        embeddings.append(emb.cpu().numpy())
        if (start // BATCH) % 50 == 0:
            print(f"  [extract] {start + len(chunk)}/{n}", flush=True)
    return np.concatenate(embeddings, axis=0)


def collect_image_paths():
    """Coleta a união de imagens em todas as partições (para extrair uma só vez)."""
    paths = set()
    parts_dir = PARTITIONS_DIR
    for pname in PARTITIONS:
        pdir = parts_dir / pname
        for cdir in sorted(pdir.glob("client_*")):
            txt = cdir / "train.txt"
            if not txt.exists():
                continue
            for line in txt.read_text().splitlines():
                p = line.strip()
                if p:
                    paths.add(p)
    return sorted(paths)


def stems_of(paths):
    return [Path(p).stem for p in paths]


def build_or_load_embeddings(device):
    if EMB_PATH.exists() and STEMS_PATH.exists():
        print(f"[skip] {EMB_PATH} já existe; carregando.")
        emb = np.load(EMB_PATH)
        stems = np.load(STEMS_PATH, allow_pickle=True)
        return emb, stems
    paths = collect_image_paths()
    print(f"[info] {len(paths)} imagens únicas a processar")
    backbone = load_backbone(CKPT)
    emb = extract_all(backbone, paths, device)
    stems = np.array(stems_of(paths))
    np.save(EMB_PATH, emb)
    np.save(STEMS_PATH, stems)
    print(f"[ok] {EMB_PATH} shape={emb.shape}")
    return emb, stems


def stems_for_partition(pname):
    """Retorna dict {client_id: [stems]} para uma partição."""
    pdir = PARTITIONS_DIR / pname
    out = {}
    for cdir in sorted(pdir.glob("client_*")):
        k = int(cdir.name.split("_")[1])
        stems = []
        for line in (cdir / "train.txt").read_text().splitlines():
            line = line.strip()
            if line:
                stems.append(Path(line).stem)
        out[k] = stems
    return out


def feat_w1_avg(emb, stems_arr, partition_clients, pca):
    """Para uma partição, computa Wasserstein-1 média par-a-par entre clientes
    ao longo das PCA_DIM direções principais."""
    stem_to_idx = {s: i for i, s in enumerate(stems_arr)}
    client_embs = {}
    for k, stems in partition_clients.items():
        idxs = [stem_to_idx[s] for s in stems if s in stem_to_idx]
        if not idxs:
            continue
        client_embs[k] = pca.transform(emb[idxs])

    keys = sorted(client_embs.keys())
    if len(keys) < 2:
        return float("nan")
    dists = []
    for i, k1 in enumerate(keys):
        for k2 in keys[i + 1:]:
            d = 0.0
            for dim in range(PCA_DIM):
                d += wasserstein_distance(client_embs[k1][:, dim],
                                          client_embs[k2][:, dim])
            dists.append(d / PCA_DIM)
    return float(np.mean(dists))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device={device}")
    emb, stems_arr = build_or_load_embeddings(device)
    print(f"[info] fitting PCA-{PCA_DIM} sobre {emb.shape[0]} embeddings de dim {emb.shape[1]}")
    pca = PCA(n_components=PCA_DIM, random_state=42).fit(emb)
    rows = []
    for pname in PARTITIONS:
        clients = stems_for_partition(pname)
        w1 = feat_w1_avg(emb, stems_arr, clients, pca)
        rows.append((pname, w1))
        print(f"  {pname:35s}  feat_w1_avg = {w1:.4f}")

    with CSV_OUT.open("w") as f:
        w = csv.writer(f)
        w.writerow(["partition", "feat_w1_avg"])
        for r in rows:
            w.writerow(r)
    print(f"[ok] {CSV_OUT}")


if __name__ == "__main__":
    main()
