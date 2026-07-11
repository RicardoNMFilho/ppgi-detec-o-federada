#!/usr/bin/env python3
"""Descritores quantitativos do VisDrone-DET (pt-BR) para a qualificação.

3 painéis: (a) instâncias por classe (log), (b) tamanho dos objetos
(normalizado pela resolução de cada imagem), (c) objetos por imagem (densidade
— o traço que separa o VisDrone do AU-AIR). Usa o split de validação.
Saída (PDF+PNG): manuscripts/dissertation/fig/visdrone_stats.{pdf,png}
"""
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

VD = Path("/home/ricardo.filho/home/datasets/visdrone/task1/VisDrone2019-DET-val")
IMAGES, ANNOTS = VD / "images", VD / "annotations"
REPO = Path(__file__).resolve().parents[3]
FIG = REPO / "manuscripts" / "dissertation" / "fig"

CLASSES_PT = {1: "Pedestre", 2: "Pessoas", 3: "Bicicleta", 4: "Carro",
              5: "Van", 6: "Caminhão", 7: "Triciclo", 8: "Tric.-toldo",
              9: "Ônibus", 10: "Motocicleta"}
BLUE, ORANGE, PURPLE = "#2c7fb8", "#de5825", "#7b3fa0"


def main():
    counts, sizes, per_img = Counter(), [], []
    for ann in ANNOTS.glob("*.txt"):
        img = IMAGES / f"{ann.stem}.jpg"
        if not img.exists():
            continue
        W, H = Image.open(img).size
        diag = np.sqrt(W * H)
        n = 0
        for line in ann.read_text().splitlines():
            p = line.split(",")
            if len(p) < 6:
                continue
            w, h, score, cat = int(p[2]), int(p[3]), int(p[4]), int(p[5])
            if score == 0 or cat not in CLASSES_PT:
                continue
            counts[cat] += 1
            sizes.append(100.0 * np.sqrt(max(w * h, 0)) / diag)
            n += 1
        per_img.append(n)
    sizes = np.asarray(sizes)
    total = int(sum(counts.values()))
    top = max(counts, key=counts.get)
    med = float(np.median(sizes))
    med_n = float(np.median(per_img))

    plt.rcParams.update({"font.size": 11, "axes.grid": True,
                         "grid.alpha": 0.3, "axes.axisbelow": True})
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))

    cats = sorted(CLASSES_PT, key=lambda c: counts.get(c, 0), reverse=True)
    ax[0].bar([CLASSES_PT[c] for c in cats], [counts.get(c, 0) for c in cats],
              color=BLUE, edgecolor="black", linewidth=0.4)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("Instâncias (log)")
    ax[0].set_title(f"(a) Distribuição de classes\n{total:,} caixas, "
                    f"{CLASSES_PT[top]} dominante".replace(",", "."))
    ax[0].tick_params(axis="x", rotation=55)
    for lbl in ax[0].get_xticklabels():
        lbl.set_ha("right")

    ax[1].hist(sizes, bins=60, range=(0, 20), color=ORANGE,
               edgecolor="black", linewidth=0.3)
    ax[1].axvline(med, color="black", ls="--", lw=1.2,
                  label=f"mediana {med:.1f}%")
    ax[1].set_xlabel(r"Tamanho do objeto: $\sqrt{w\cdot h}$ (% da imagem)")
    ax[1].set_ylabel("Caixas")
    ax[1].set_title("(b) Tamanho dos objetos\nobjetos ainda menores")
    ax[1].legend(fontsize=9)

    ax[2].hist(per_img, bins=40, color=PURPLE, edgecolor="black", linewidth=0.3)
    ax[2].axvline(med_n, color="black", ls="--", lw=1.2,
                  label=f"mediana {med_n:.0f}")
    ax[2].set_xlabel("Objetos por imagem")
    ax[2].set_ylabel("Imagens")
    ax[2].set_title("(c) Densidade de objetos\ncenas muito mais densas")
    ax[2].legend(fontsize=9)

    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = FIG / f"visdrone_stats.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        print(f"[ok] {p}")
    print(f"total={total} top={CLASSES_PT[top]} med_size={med:.2f} "
          f"med_objs/img={med_n:.0f}")


if __name__ == "__main__":
    main()
