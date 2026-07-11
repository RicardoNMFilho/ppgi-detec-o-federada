# ROADMAP — Próximos Experimentos

Planejamento priorizado dos experimentos de Aprendizado Federado (FL) que faltam para fechar as
perguntas de pesquisa da dissertação e preencher as tabelas de resultados. Ancorado nas perguntas
QP1/QP2 e no cronograma 2026 da dissertação (`manuscripts/dissertation/`).

> Fonte da verdade: perguntas e objetivos em `capIntroducao.tex`; cenários C0–C6 e cronograma
> (Tabela 4.4) em `capResults.tex`; resultados executados e caracterização de skew em
> `capResultadosParciais.tex`. **Mantenha este arquivo reconciliado com o cronograma da dissertação.**

## Contexto

- **QP1 — dependência de regime.** Sob particionamento natural por sessão de voo (1 voo = 1 cliente),
  algoritmos de heterogeneidade (FedProx, SCAFFOLD) preservam/ampliam a vantagem sobre FedAvg que
  têm no Dirichlet sintético? O resultado central é que **a ordenação dos algoritmos depende do regime
  de partição** — os dois regimes são quase ortogonais no espaço de skew (Dirichlet maximiza
  *label-skew*, KL≈0,45; natural maximiza *feature-skew*, W1≈0,105, ~6× maior).
- **QP2 — limiar de viabilidade.** O custo de coordenar a federação compensa o ganho sobre o melhor
  modelo local-only por cliente, quando a heterogeneidade emerge das sessões de voo? Critério:
  FL é viável sse `mAP_FL_global > mAP_local_best`.
- **Já entregue (até jul/2026):** pipeline FL + YOLOv8n (Flower + Ultralytics); **matriz AU-AIR
  K=8 completa com 3 sementes** — FedAvg/FedProx/SCAFFOLD × {natural, Dirichlet α=0,5, Dirichlet
  α=0,3} (grade Dirichlet concluída em 25/06); replicação NIID-Bench validada; teto centralizado
  medido (0,365); descritores quantitativos do AU-AIR (`analysis/plot_auair_stats.py`). Escrita:
  submissão ENIAC 2026 (28/05), papers KDMILE e SBESC (track Embedded AI) + slides, capítulo de
  resultados parciais.

## Estado atual — matriz de cobertura

AU-AIR, K=8, YOLOv8-nano, R=10 rounds, E=15 epochs locais, batch 64, SGD lr0=0,01.

```
              Natural (bysession)   Dirichlet α=0,5      Dirichlet α=0,3
              s0    s1    s2         s0    s1    s2        s0    s1    s2
FedAvg        ✓     ✓     ✓          ✓     ✓     ✓         ✓     ✓     ✓
FedProx       ✓     ✓     ✓          ✓     ✓     ✓         ✓     ✓     ✓
SCAFFOLD      ✓     ✓     ✓          ✓     ✓     ✓         ✓     ✓     ✓
FedNova       ✗     ✗     ✗          ✗     ✗     ✗         ✗     ✗     ✗   (impl.+chain prontas, nunca rodou)
MOON          ~     ✗     ✗          ✗     ✗     ✗         ✗     ✗     ✗   (só natural s0, 6/10 rounds)
```

- **Matriz das 3-vias completa (27 corridas):** s0 das 3-vias (natural + Dirichlet α=0,5) em
  `fed_yolo/runs/fl_runs/paper_eniac/`; demais sementes e todo o α=0,3 no nível de
  `fed_yolo/runs/fl_runs/` (`{fedavg,fedprox,scaffold}_{natbs,dir05,dir03}_K8[_s{1,2}]/`).
- **NIID-Bench / CIFAR-10:** replicado (FedAvg/FedProx/SCAFFOLD × 3 sementes), ordenação
  SCAFFOLD > FedProx ≈ FedAvg preservada vs. Li et al. (2022); diferenças < 2,5 pp.
- **Teto centralizado AU-AIR:** mAP@0,5 = 0,365 (já medido).
- **Resultado consolidado (mean ± σ, 3 sementes):** natural SCAFFOLD > FedAvg ≈ FedProx
  (+2,16 ± 0,23 pp sobre FedAvg); α=0,5 empate (FedProx com leve vantagem); α=0,3 SCAFFOLD degrada
  (final 0,281, σ ~6× maior). Confirma QP1 com barra de erro nos dois regimes.

## Fases priorizadas

Cada corrida FL custa ~horas de GPU. Resultados sempre em `fed_yolo/runs/fl_runs/<run>/`
(`config.json`, `history.json` com `per_class`, `weights/{last,best,round_NNN}.pt`).

### Fase 0 — Fechar a matriz AU-AIR Dirichlet · responde QP1 com variância · **CONCLUÍDA (25/06)**

**Lacuna (resolvida):** Dirichlet α=0,5 só tinha semente 0 e o regime extremo α=0,3 não tinha
nenhuma corrida. Sem 3 sementes em ambos os α não havia barra de erro no regime sintético.

**Feito (15 corridas):** FedAvg, FedProx e SCAFFOLD em α=0,5 (sementes 1 e 2) e α=0,3 (sementes
0, 1 e 2), via `K8_dirichlet_grid.sh` (disparado 18/06, concluído 25/06, GTX 1080 Ti). Resultados
em `fed_yolo/runs/fl_runs/{fedavg,fedprox,scaffold}_dir0{5,3}_K8[_s{1,2}]/`, cada um com
`history.json` de 10 rounds.

**Saída:** matriz de 3 sementes fechada em natural + α=0,5 + α=0,3, base dos números `x̄ ± σ` das
Tabelas dos papers (ENIAC/KDMILE/SBESC) e do capítulo de resultados parciais.

### Fase 1 — Baseline local-only por cliente + teto (jul) · responde QP2 · **PRÓXIMO**

**Lacuna:** não existe runner local-only. Sem ele não há como medir `Δ = mAP_FL_global − mAP_local_best`,
que é a resposta direta de QP2. O teto centralizado AU-AIR já está medido (0,365).

**Fazer:** para cada cliente k, treinar YOLOv8n só com `D_k` sob o mesmo orçamento `R·E` (epochs
efetivas ajustadas para passos/amostra comparáveis), avaliar no teste global, computar
`mAP_local_best` e `mAP_local_avg`. Aplicar nos dois regimes (natural e Dirichlet).

**Bloqueio:** escrever o script local-only (não há chain para isso). Reusar `ultralytics_glue.py`
para get/set de pesos e o mesmo split de teste de `fed_avg.py`.

### Fase 2 — Bateria VisDrone (jul–set) · generaliza QP1/QP2

**Lacuna:** VisDrone só tem `visdrone_meta.csv` — sem imagens/labels/splits nem partições.

**Fazer:** (1) popular `data/visdrone/` (imagens/labels, splits, símlinks) via `detectors/visdrone_setup/`;
(2) gerar partições Dirichlet + natural por sequência; (3) repetir 3-vias (FedAvg/FedProx/SCAFFOLD)
nos dois regimes. Confirma se o achado de regime se sustenta num 2º dataset.

### Fase 3 — Multi-detector (ago–out) · objetivo específico 1

**Fazer:** integrar YOLOv5s, Faster R-CNN e RT-DETR (além do YOLOv8n) e rodar a bateria
4-detectores × 3-algoritmos × 2-datasets. `detectors/fasterrcnn/` já iniciado. Como `fl_core` é
model-agnostic, o esforço é de *glue* análogo a `ultralytics_glue.py` por detector.

### Fase 4 — Extensão algorítmica (out–nov) · trabalho futuro

Mantida como fase posterior; o núcleo da dissertação permanece FedAvg/FedProx/SCAFFOLD.

- **FedNova:** implementação e `K8_fednova.sh` **prontos, nunca executados**. É o caso ideal para
  *quantity-skew* (frames/cliente variam ~9× no natural, 535→4 902). Baixo custo de execução.
- **MOON:** só `moon_natbs_K8` (natural, s0) e **incompleto (6/10 rounds)** — refazer e estender
  para sementes 1/2 e para Dirichlet.
- **FedBN, FedDyn:** ainda não implementados em `fl_core/algorithms/`.

### Fase 5 — Assimetria × degradação + calibração IHc (out–nov) · objetivo específico 4

**Fazer:** correlacionar a degradação federada com a assinatura de skew,
`Δ_mAP = f(KL_label, W1_feature, CoV_quantity)`, sobre todos os cenários executados; calibrar o
limiar IHc\* (Índice de Heterogeneidade Composta) e propor a heurística de decisão
(qual algoritmo / federar vs. treinar local). Usa `analysis/` (métricas de skew, embeddings, t-SNE).

## Backlog — cenários da metodologia ainda não instanciados na pipeline FL

A metodologia define C0–C6; só C1 (Dirichlet *label-skew*) e C6 (natural por voo) foram rodados.
Faltam, se houver tempo:

- **C0 — IID** (split aleatório uniforme): baseline de referência.
- **C2 — *feature-skew*** por *buckets* de altitude (`auair_altitude.py` já existe) / domínio visual.
- **C3 — *quantity-skew*** (razão ≥10:1 entre maior/menor cliente).
- **C4/C5 — compostos sintéticos** (label+feature; label+feature+quantity).

## Reprodutibilidade

- Ambiente: chains do `fed_yolo` fazem `source` do `.venv` na raiz (→ `/data/ricardo.filho/.venv-fed-yolo`);
  alternativa interativa `conda activate fed-yolo`. NIID-Bench usa `conda activate niid-bench`.
- Sementes: `{0, 1, 2}`; semente por round = `seed + 1000·t`.
- Salvar sempre checkpoints `{last,best,round_NNN}.pt` e `per_class` no `history.json`.
- Limpeza de cache antes de cada corrida: `rm -f experiments/data/auair/*.cache`.

## Riscos / dependências

- **Setup do VisDrone** (Fase 2) é pré-requisito de tudo que envolve o 2º dataset — é o maior bloqueio.
- **Tempo de GPU:** matriz Dirichlet (Fase 0) ≈ 6 corridas; bateria multi-detector (Fase 3) é o item
  mais caro. Sequenciar via chains (`set -uo pipefail`, tmux/`nohup`).
- **Runner local-only** (Fase 1) ainda precisa ser escrito — não existe chain para isso.
