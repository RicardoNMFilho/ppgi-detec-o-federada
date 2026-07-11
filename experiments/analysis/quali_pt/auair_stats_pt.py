#!/usr/bin/env python3
"""Descritores quantitativos do AU-AIR (pt-BR) para a qualificação.

3 painéis: (a) instâncias por classe (log), (b) tamanho dos objetos,
(c) quadros por sessão de voo. Nomes de classe em português.
Saída (PDF+PNG): manuscripts/dissertation/fig/auair_stats.{pdf,png}
"""
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[3]
LABELS = REPO / "experiments" / "data" / "auair" / "labels"
NATURAL = REPO / "experiments" / "data" / "auair" / "partitions" / "natural_bysession_K8"
FIG = REPO / "manuscripts" / "dissertation" / "fig"

CLASSES_PT = ["Pessoa", "Carro", "Caminhão", "Van", "Motocicleta",
              "Bicicleta", "Ônibus", "Reboque"]
BLUE, ORANGE, GREEN = "#2c7fb8", "#de5825", "#3cb371"


def main():
    counts, sizes = Counter(), []
    for txt in LABELS.glob("*.txt"):
        for line in txt.read_text().splitlines():
            p = line.split()
            if len(p) != 5:
                continue
            counts[int(p[0])] += 1
            sizes.append(np.sqrt(max(float(p[3]) * float(p[4]), 0.0)))
    sizes = np.asarray(sizes)
    sess = [sum(1 for _ in (NATURAL / f"client_{k}" / "train.txt").open())
            for k in range(8)]

    total = int(sum(counts.values()))
    car_pct = 100.0 * counts.get(1, 0) / total
    med = 100.0 * float(np.median(sizes))

    plt.rcParams.update({"font.size": 11, "axes.grid": True,
                         "grid.alpha": 0.3, "axes.axisbelow": True})
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))

    vals = [counts.get(i, 0) for i in range(8)]
    order = np.argsort(vals)[::-1]
    ax[0].bar([CLASSES_PT[i] for i in order], [vals[i] for i in order],
              color=BLUE, edgecolor="black", linewidth=0.4)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("Instâncias (log)")
    ax[0].set_title(f"(a) Distribuição de classes\n{total:,} caixas, "
                    f"Carro = {car_pct:.0f}%".replace(",", "."))
    ax[0].tick_params(axis="x", rotation=55)
    for lbl in ax[0].get_xticklabels():
        lbl.set_ha("right")

    ax[1].hist(100.0 * sizes, bins=60, range=(0, 25),
               color=ORANGE, edgecolor="black", linewidth=0.3)
    ax[1].axvline(med, color="black", ls="--", lw=1.2,
                  label=f"mediana {med:.1f}%")
    ax[1].set_xlabel(r"Tamanho do objeto: $\sqrt{w\cdot h}$ (% da imagem)")
    ax[1].set_ylabel("Caixas")
    ax[1].set_title("(b) Tamanho dos objetos\nregime de objetos pequenos")
    ax[1].legend(fontsize=9)

    ax[2].bar([f"S{k+1}" for k in range(8)], sess,
              color=GREEN, edgecolor="black", linewidth=0.4)
    ax[2].set_ylabel("Quadros de treino")
    ax[2].set_title(f"(c) Quadros por sessão de voo\n"
                    f"{min(sess)}–{max(sess)} "
                    f"({max(sess)/max(min(sess),1):.0f}×, assimetria de quantidade)")

    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = FIG / f"auair_stats.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        print(f"[ok] {p}")
    print(f"total={total} car%={car_pct:.1f} med={med:.2f} "
          f"sess={min(sess)}-{max(sess)}")


if __name__ == "__main__":
    main()
