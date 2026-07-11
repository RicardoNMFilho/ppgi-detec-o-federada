#!/usr/bin/env python3
"""Métricas quantitativas para comparar partições.

Para cada partição (sintética Dirichlet ou natural), calcula:
  - label_kl_avg  : média sobre clientes de D_KL(P_k(y) || P(y))
  - label_kl_max  : pior caso (cliente mais enviesado)
  - label_emd_avg : Earth-Mover dist. sobre o simplex de classes
  - cov_size      : coef. de variação do nº de imagens por cliente (quantity)
  - feat_kl_avg   : (VisDrone) KL sobre distribuição de resoluções por cliente
                    (AU-AIR)   KL sobre distribuição de buckets de altitude

Suporta os 3 esquemas de JSON gerados no projeto:
  - dirichlet.py    (client_images + stats[k][cls]=count)
  - natural.py      (stats[k] com class_counts, resolutions, n_images)
  - auair_*.py      (stats[k] com class_counts, altitude_*_m, n_images)

Uso:
    python partition_metrics.py partition_*.json --out metrics.csv [--meta meta.csv]
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

EPS = 1e-12


def kl(p, q):
    """KL(p || q) sobre vetores 1-D. Adiciona EPS para evitar log(0)."""
    p = np.asarray(p, dtype=float) + EPS
    q = np.asarray(q, dtype=float) + EPS
    p /= p.sum(); q /= q.sum()
    return float(np.sum(p * np.log(p / q)))


def emd_1d(p, q):
    """Earth-Mover Distance discreta sobre o simplex (sortindo os índices).
    Para distribuições categóricas sem ordem natural, usamos a métrica L1/2
    como aproximação: 0.5 * sum |p_i - q_i|."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p /= p.sum() + EPS; q /= q.sum() + EPS
    return float(0.5 * np.sum(np.abs(p - q)))


def cov(values):
    """Coeficiente de variação (std/mean)."""
    v = np.asarray(values, dtype=float)
    if v.mean() == 0:
        return 0.0
    return float(v.std() / v.mean())


def load_metadata(meta_csv):
    """Lê CSV com colunas image_stem,resolution,altitude_m (ambas opcionais)."""
    res = {}
    alt = {}
    if not meta_csv:
        return res, alt
    with Path(meta_csv).open() as f:
        reader = csv.DictReader(f)
        for r in reader:
            stem = Path(r.get("image_name", r.get("image_stem", ""))).stem
            if r.get("resolution"):
                res[stem] = r["resolution"]
            if r.get("altitude_m"):
                try:
                    alt[stem] = float(r["altitude_m"])
                except ValueError:
                    pass
    return res, alt


def extract_label_dists(data):
    """Retorna (label_dists, sizes): lista de Counters de classes por cliente
    e lista de tamanhos (nº de imagens ou nº de boxes)."""
    stats = data["stats"]
    label_dists = []
    sizes = []
    for k_str in sorted(stats, key=lambda s: int(s)):
        s = stats[k_str]
        # Tres esquemas suportados:
        if isinstance(s, dict) and "class_counts" in s:
            counts = s["class_counts"]
            size = s.get("n_images", sum(int(v) for v in counts.values()))
        else:
            # dirichlet.py: stats[k] = {cls_idx: count}
            counts = s
            size = sum(int(v) for v in counts.values())
        c = Counter({int(c): int(n) for c, n in counts.items()})
        label_dists.append(c)
        sizes.append(size)
    return label_dists, sizes


def _stems_for_client(data, k_str):
    """Resolve a lista de stems (sem extensão) para o cliente k_str em qualquer
    schema (Dirichlet ou Natural by-session)."""
    if "client_images" in data:
        return list(data["client_images"].get(k_str, []))
    s = data["stats"].get(k_str, {})
    if isinstance(s, dict) and "images" in s:
        return [Path(x).stem for x in s["images"]]
    return []


def extract_feat_dists(data, meta_res, meta_alt):
    """Distribuição de resoluções OU altitudes (buckets de 5m) por cliente,
    PER IMAGEM via meta_alt/meta_res quando disponível — bem mais informativo
    que reduzir o cliente a sua altitude média. Retorna lista de Counters."""
    stats = data["stats"]
    feat_dists = []
    for k_str in sorted(stats, key=lambda s: int(s)):
        s = stats[k_str]

        # 1) resolução por imagem (VisDrone natural ou Dirichlet+meta_res)
        if isinstance(s, dict) and s.get("resolutions"):
            feat_dists.append(Counter({k: int(v) for k, v in s["resolutions"].items()}))
            continue
        if meta_res:
            stems = _stems_for_client(data, k_str)
            c = Counter(meta_res[stem] for stem in stems if stem in meta_res)
            feat_dists.append(c if c else None)
            continue

        # 2) altitude por imagem em buckets de 5m (AU-AIR — qualquer esquema)
        if meta_alt:
            stems = _stems_for_client(data, k_str)
            c = Counter()
            for stem in stems:
                if stem in meta_alt:
                    bucket = int(meta_alt[stem] // 5) * 5
                    c[f"alt_{bucket}-{bucket+5}m"] += 1
            feat_dists.append(c if c else None)
            continue

        # 3) sem meta — fallback: altitude média do cliente como bucket único.
        # Subestima KL pq trata cada cliente como pontual (ignora dispersão interna).
        if isinstance(s, dict) and "altitude_mean_m" in s:
            bucket = int(s["altitude_mean_m"] // 5) * 5
            c = Counter()
            c[f"alt_{bucket}-{bucket+5}m"] = s.get("n_images", 0)
            feat_dists.append(c)
            continue

        feat_dists.append(None)
    return feat_dists


def metrics_for(data, meta_res, meta_alt):
    label_dists, sizes = extract_label_dists(data)
    if not label_dists:
        return None
    n_classes = max(max(c) for c in label_dists if c) + 1
    # P_global(y)
    total = Counter()
    for c in label_dists: total.update(c)
    pg = np.array([total[i] for i in range(n_classes)], dtype=float)
    pg /= pg.sum() + EPS
    # KL e EMD por cliente
    kls = []; emds = []
    for c in label_dists:
        if sum(c.values()) == 0:
            continue
        pk = np.array([c.get(i, 0) for i in range(n_classes)], dtype=float)
        pk /= pk.sum()
        kls.append(kl(pk, pg))
        emds.append(emd_1d(pk, pg))
    out = {
        "n_clients": len(label_dists),
        "n_classes": n_classes,
        "label_kl_avg":  float(np.mean(kls)) if kls else None,
        "label_kl_max":  float(np.max(kls))  if kls else None,
        "label_emd_avg": float(np.mean(emds)) if emds else None,
        "cov_size":      cov(sizes),
        "min_size":      int(min(sizes)),
        "max_size":      int(max(sizes)),
    }
    # feature/quality KL
    feat_dists = extract_feat_dists(data, meta_res, meta_alt)
    feat_dists = [c for c in feat_dists if c]
    if feat_dists and len(feat_dists) >= 2:
        feat_keys = sorted({k for c in feat_dists for k in c})
        fg = np.zeros(len(feat_keys))
        for c in feat_dists:
            for i, k in enumerate(feat_keys):
                fg[i] += c.get(k, 0)
        fg /= fg.sum() + EPS
        f_kls = []
        for c in feat_dists:
            fk = np.array([c.get(k, 0) for k in feat_keys], dtype=float)
            if fk.sum() == 0:
                continue
            fk /= fk.sum()
            f_kls.append(kl(fk, fg))
        out["feat_kl_avg"] = float(np.mean(f_kls)) if f_kls else None
        out["feat_dim"] = len(feat_keys)
    else:
        out["feat_kl_avg"] = None
        out["feat_dim"] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("partitions", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--meta", type=Path, default=None,
                    help="CSV com image_name,resolution,altitude_m (para Dirichlet)")
    args = ap.parse_args()
    meta_res, meta_alt = load_metadata(args.meta)
    rows = []
    for pj in args.partitions:
        data = json.loads(pj.read_text())
        m = metrics_for(data, meta_res, meta_alt)
        if m is None:
            print(f"[skip] {pj.name}: sem dados", file=sys.stderr)
            continue
        m["partition"] = pj.stem
        rows.append(m)
    # imprime tabela
    cols = ["partition", "n_clients", "label_kl_avg", "label_kl_max",
            "label_emd_avg", "feat_kl_avg", "cov_size", "min_size", "max_size"]
    print(",".join(cols))
    for r in rows:
        print(",".join(f"{r.get(c, ''):.4f}" if isinstance(r.get(c), float)
                       else str(r.get(c, "")) for c in cols))
    if args.out:
        with args.out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows: w.writerow({k: r.get(k) for k in cols})
        print(f"\n[ok] CSV em {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
