# SBESC 2026 — paper

Submissão para o *Brazilian Symposium on Computing Systems Engineering*
(SBESC 2026), derivada do mesmo trabalho do ENIAC/KDMILE, reformulada para o
track **Embedded Artificial Intelligence**.

Formato **IEEE two-column** (IEEEtran) — exigência do SBESC. As classes oficiais
`IEEEtran.cls` e `IEEEtran.bst` (públicas, do CTAN) já estão nesta pasta, então
compila direto.

## Build

```bash
pdflatex -interaction=nonstopmode paper.tex
bibtex   paper
pdflatex -interaction=nonstopmode paper.tex
pdflatex -interaction=nonstopmode paper.tex
```

Compila limpo: **5 páginas** (limite 6), 24 referências, 0 erros, 0 overfull.

## Diretrizes do SBESC 2026 atendidas

| Regra | SBESC 2026 | Aqui |
|---|---|---|
| Template | IEEE two-column conference | `\documentclass[conference]{IEEEtran}` |
| Limite | full paper ≤ 6 páginas | **5 páginas** |
| Idioma | EN (IEEE Xplore) / PT-ES (SBC OpenLib) | **Inglês** |
| Citações | numéricas IEEE `[n]` | `\cite` + `IEEEtran.bst` |
| Autores | visíveis | Ricardo N. M. Filho, Rosiane de Freitas (IComp/UFAM) |

## Adaptação (vs. ENIAC/KDMILE)

Mesmo conteúdo experimental (design, resultados, números); mudou:

- **Formato**: SBC/kdmile (single-column, autor-ano) → **IEEE two-column,
  citações numéricas** (`\cite`, todas as menções convertidas).
- **Enquadramento Embedded AI**: resumo e introdução reescritos em torno de
  sistemas embarcados/edge (SWaP, inferência on-board, FL na borda) e da
  implicação de *deployment*: qual algoritmo de agregação embarcar num enxame
  real. Fecho ("Final Remarks") com a implicação para embedded-AI.
- Figuras largas (skew map, convergência) em `figure*` (duas colunas); t-SNE
  em coluna única.

## Figuras

- `skew_map_K8.png`, `feat_tsne.png`, `fl_3way_crossregime.png` — herdadas do
  ENIAC/dissertação.
- **`map_by_regime.png`** (Fig. 4, nova) — mAP@0.5 final por algoritmo × regime,
  com barras de erro e teto centralizado; gerada com matplotlib a partir dos
  números da Tabela II.
- **`infer_1..3.jpg`** (Fig. 5, nova) — detecções do YOLOv8-nano federado
  (SCAFFOLD, Dir $\alpha$=0.5) em frames de teste do AU-AIR; geradas rodando o
  modelo (`scaffold_dir05_K8/weights/best.pt`, carregado via
  `yolov8n_auair_init.pt` + `fuse()`) sobre `data/auair/test.txt`.

- **`methodology_fluxogram.png`** (Fig. 1, `[H]` coluna única na abertura da
  Seção III) — fluxograma da metodologia em 5 blocos (dataset → particionamento
  → setup FL → treino por round → avaliação). Fornecida pelo autor.

- `auair_dataset.jpg` (Fig. 2) — frame do AU-AIR com caixas
  *ground-truth* (36 objetos), gerado desenhando os rótulos YOLO sobre um
  frame de teste.

- **`auair_stats.png`** (Fig. 2, nova) — descritores quantitativos do AU-AIR
  em 3 painéis: (a) instâncias por classe (log; Car = 78%), (b) distribuição
  de tamanho dos objetos (mediana ~5,7% da imagem), (c) quadros por sessão de
  voo (535–4902, ~9×). Gerada por `experimentos/analysis/plot_auair_stats.py`
  a partir dos rótulos YOLO e da partição natural.

- **`auair_variety.png`** (Fig. 3, nova) — grade de 8 instâncias (uma por
  sessão de voo, S1–S8), ordenadas por altitude (12–30 m), mostrando a
  variedade de visada/escala/cena entre sessões (o feature-skew natural).
  Gerada por `experimentos/analysis/plot_auair_variety.py` a partir da
  telemetria (`frame_telemetry.csv`: altitude, n_boxes).

Tabelas: **Tabela I (trabalhos relacionados) fechada** (grid com `|`);
**Tabela II (resultados) aberta** (`booktabs`).

### Figuras vetoriais (PDF)

Os gráficos matplotlib são incluídos em **PDF vetorial** (zoom sem perda) — o
`\includegraphics` omite a extensão, então o pdflatex prefere o `.pdf` ao
`.png` irmão. Geradores EN reproduzíveis em
`experimentos/analysis/sbesc_en/` (`skew_map_en.py`, `feat_tsne_en.py`,
`fl_3way_en.py`, `map_by_regime_en.py`) e `analysis/plot_auair_stats.py`;
lêem os dados de `analysis/cache/` (`skew_metrics_K8.csv`,
`feature_skew_w1.csv`, `embeddings.npy`) e das corridas em
`fed_yolo/runs/fl_runs/paper_eniac/`.

As fotos (`auair_dataset`, `auair_variety`, `infer_1..3`,
`methodology_fluxogram`) também são incluídas como **PDF** (raster embutido,
sem ganho de resolução — só consistência de formato): `auair_variety` sai
direto do matplotlib (rótulos vetoriais, fotos embutidas); as demais são o
PNG/JPEG embrulhado em PDF via PIL. **Todas as figuras do paper são PDF.**
Obs.: o `methodology_fluxogram` é raster embrulhado; para qualidade máxima,
reexporte-o como PDF/SVG vetorial da ferramenta de origem.

## Slides da apresentação

`apresentacao/main.tex` — deck Beamer que **segue o template da defesa de
qualificação** (`../../../apresentacao`): tema Madrid + infolines + circles,
azul-UFAM, divisores de seção em tikz, numeração de frame, `\acrofoot`. Em
**inglês**. Estrutura **separada por seção** via `\input` (como o template):

```
apresentacao/
  main.tex                 (preâmbulo + \input)
  img/                     (logos ufam/icomp/ppgi)
  Opening/      01-title (logo SBESC + logos institucionais)
                02-outline
  Introduction/ 01-context, 02-problem, 03-questions
  RelatedWork/  01-comparison        (seção própria)
  Method/       01-dataset, 01a-dataset-stats, 01a2-variety, 01b-detector,
                01c-protocol, 02-regimes, 03-algorithms, 04-metrics
  Results/      01-skew-space, 01b-tsne, 02-ordering, 03-convergence,
                03b-results-table, 04-detections
  Conclusion/   01-takeaway, 02-future
  Closing/      01-thanks
```

Build: `pdflatex main.tex` (2x). 28 frames (22 numerados + divisores + capa),
base 11pt, corpo em `\small` (fonte maior), figuras de `../fig/`.
Apresentador: **Ricardo N. M. Filho** (Rosiane como orientadora). Inclui slide
de **trabalhos relacionados** (tabela fechada), slide conceitual dos **dois
regimes**, slide dos **três algoritmos** (FedAvg/FedProx/SCAFFOLD) e slide de
**métricas** (KL, $W_1$, CoV, mAP). Logo do SBESC (`img/sbesc_logo.png`, do
site do evento) na capa.

## Pendências

1. **Rótulos em português nas figuras herdadas.** `fl_3way_crossregime.png`
   (Fig. 3) e possivelmente `skew_map`/`feat_tsne` têm eixos em pt-BR
   ("Round de comunicação", "Teto centralizado") — destoam num paper em inglês.
   Vale regenerá-las em inglês (scripts em `experimentos/analysis/plot_*.py` /
   `experimentos/fed_yolo/scripts/`).
2. **Prazo**: submissão SBESC 2026 estendida para **19/07/2026** (aberto).
3. **Autoria/idioma**: confirmar nomes/ordem; para SBC OpenLib o corpo pode ir
   em português (IEEE Xplore exige inglês).
