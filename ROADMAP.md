# ROADMAP — Upcoming Experiments

Prioritized plan of the Federated Learning (FL) experiments still needed to answer the
dissertation's research questions and fill the result tables. Anchored on questions RQ1/RQ2 and on
the dissertation's 2026 schedule (`manuscripts/dissertation/`).

> Source of truth: questions and objectives in `capIntroducao.tex`; scenarios C0–C6 and the schedule
> (Table 4.4) in `capResults.tex`; executed results and skew characterization in
> `capResultadosParciais.tex`. **Keep this file reconciled with the dissertation schedule.**

## Context

- **RQ1 — regime dependence.** Under natural per-flight-session partitioning (1 flight = 1 client),
  do heterogeneity algorithms (FedProx, SCAFFOLD) preserve or widen the advantage over FedAvg that
  they hold under synthetic Dirichlet? The central finding is that **the algorithm ordering depends
  on the partition regime** — the two regimes are nearly orthogonal in skew space (Dirichlet
  maximizes *label-skew*, KL ≈ 0.45; natural maximizes *feature-skew*, W1 ≈ 0.105, ~6× higher).
- **RQ2 — viability threshold.** Does the cost of coordinating the federation pay off over the best
  per-client local-only model, when heterogeneity emerges from flight sessions? Criterion: FL is
  viable iff `mAP_FL_global > mAP_local_best`.
- **Delivered (through Jul/2026):** FL pipeline + YOLOv8n (Flower + Ultralytics); **complete AU-AIR
  K=8 matrix with 3 seeds** — FedAvg/FedProx/SCAFFOLD × {natural, Dirichlet α=0.5, Dirichlet α=0.3}
  (Dirichlet grid finished on Jun 25); validated NIID-Bench replication; measured centralized
  ceiling (0.365); quantitative AU-AIR descriptors (`analysis/plot_auair_stats.py`). Writing: ENIAC
  2026 submission (May 28), KDMILE and SBESC papers (Embedded AI track) + slides, partial-results
  chapter.

## Current state — coverage matrix

AU-AIR, K=8, YOLOv8-nano, R=10 rounds, E=15 local epochs, batch 64, SGD lr0=0.01.

```
              Natural (bysession)   Dirichlet a=0.5      Dirichlet a=0.3
              s0    s1    s2         s0    s1    s2        s0    s1    s2
FedAvg        v     v     v          v     v     v         v     v     v
FedProx       v     v     v          v     v     v         v     v     v
SCAFFOLD      v     v     v          v     v     v         v     v     v
FedNova       x     x     x          x     x     x         x     x     x    (impl.+chain ready, never run)
MOON          ~     x     x          x     x     x         x     x     x    (only natural s0, 6/10 rounds)
```

- **Complete 3-way matrix (27 runs):** the 3-way s0 runs (natural + Dirichlet α=0.5) live in
  `fed_yolo/runs/fl_runs/paper_eniac/`; the remaining seeds and all of α=0.3 sit at the
  `fed_yolo/runs/fl_runs/` level (`{fedavg,fedprox,scaffold}_{natbs,dir05,dir03}_K8[_s{1,2}]/`).
- **NIID-Bench / CIFAR-10:** replicated (FedAvg/FedProx/SCAFFOLD × 3 seeds); the ordering
  SCAFFOLD > FedProx ≈ FedAvg is preserved vs. Li et al. (2022), with differences < 2.5 pp.
- **AU-AIR centralized ceiling:** mAP@0.5 = 0.365 (measured).
- **Consolidated result (mean ± σ, 3 seeds):** natural SCAFFOLD > FedAvg ≈ FedProx
  (+2.16 ± 0.23 pp over FedAvg); α=0.5 tie (FedProx with a slight edge); α=0.3 SCAFFOLD degrades
  (final 0.281, σ ~6× larger). Confirms RQ1 with error bars in both regimes.

## Prioritized phases

Each FL run costs ~hours of GPU. Results always in `fed_yolo/runs/fl_runs/<run>/`
(`config.json`, `history.json` with `per_class`, `weights/{last,best,round_NNN}.pt`).

### Phase 0 — Close the AU-AIR Dirichlet matrix · answers RQ1 with variance · **DONE (Jun 25)**

**Gap (resolved):** Dirichlet α=0.5 only had seed 0, and the extreme regime α=0.3 had no run at all.
Without 3 seeds in both α values there were no error bars in the synthetic regime.

**Done (15 runs):** FedAvg, FedProx and SCAFFOLD at α=0.5 (seeds 1 and 2) and α=0.3 (seeds 0, 1
and 2), via `K8_dirichlet_grid.sh` (launched Jun 18, finished Jun 25, GTX 1080 Ti). Results in
`fed_yolo/runs/fl_runs/{fedavg,fedprox,scaffold}_dir0{5,3}_K8[_s{1,2}]/`, each with a 10-round
`history.json`.

**Output:** 3-seed matrix closed on natural + α=0.5 + α=0.3, the basis for the `x̄ ± σ` numbers in
the paper tables (ENIAC/KDMILE/SBESC) and the partial-results chapter.

### Phase 1 — Per-client local-only baseline + ceiling (Jul) · answers RQ2 · **NEXT**

**Gap:** there is no local-only runner. Without it there is no way to measure
`Δ = mAP_FL_global − mAP_local_best`, the direct answer to RQ2. The AU-AIR centralized ceiling is
already measured (0.365).

**To do:** for each client k, train YOLOv8n on `D_k` only under the same `R·E` budget (effective
epochs adjusted for comparable per-sample steps), evaluate on the global test set, and compute
`mAP_local_best` and `mAP_local_avg`. Apply to both regimes (natural and Dirichlet).

**Blocker:** write the local-only script (there is no chain for it). Reuse `ultralytics_glue.py` for
weight get/set and the same test split as `fed_avg.py`.

### Phase 2 — VisDrone battery (Jul–Sep) · generalizes RQ1/RQ2

**Gap:** VisDrone only has `visdrone_meta.csv` — no images/labels/splits or partitions.

**To do:** (1) populate `data/visdrone/` (images/labels, splits, symlinks) via
`detectors/visdrone_setup/`; (2) generate Dirichlet + natural-per-sequence partitions; (3) repeat the
3-way (FedAvg/FedProx/SCAFFOLD) in both regimes. Confirms whether the regime finding holds on a
second dataset.

### Phase 3 — Multi-detector (Aug–Oct) · specific objective 1

**To do:** integrate YOLOv5s, Faster R-CNN and RT-DETR (besides YOLOv8n) and run the
4-detectors × 3-algorithms × 2-datasets battery. `detectors/fasterrcnn/` is already started. Since
`fl_core` is model-agnostic, the effort is *glue* analogous to `ultralytics_glue.py` per detector.

### Phase 4 — Algorithmic extension (Oct–Nov) · future work

Kept as a later phase; the dissertation core stays on FedAvg/FedProx/SCAFFOLD.

- **FedNova:** implementation and `K8_fednova.sh` **ready, never executed**. It is the ideal case for
  *quantity-skew* (frames/client vary ~9× in the natural regime, 535→4,902). Low run cost.
- **MOON:** only `moon_natbs_K8` (natural, s0) and **incomplete (6/10 rounds)** — redo and extend to
  seeds 1/2 and to Dirichlet.
- **FedBN, FedDyn:** not yet implemented in `fl_core/algorithms/`.

### Phase 5 — Asymmetry × degradation + CHI calibration (Oct–Nov) · specific objective 4

**To do:** correlate the federated degradation with the skew signature,
`Δ_mAP = f(KL_label, W1_feature, CoV_quantity)`, over all executed scenarios; calibrate the CHI\*
threshold (Composite Heterogeneity Index) and propose the decision heuristic (which algorithm /
federate vs. train locally). Uses `analysis/` (skew metrics, embeddings, t-SNE).

## Backlog — methodology scenarios not yet instantiated in the FL pipeline

The methodology defines C0–C6; only C1 (Dirichlet *label-skew*) and C6 (natural per-flight) have been
run. Missing, time permitting:

- **C0 — IID** (uniform random split): reference baseline.
- **C2 — *feature-skew*** by altitude *buckets* (`auair_altitude.py` already exists) / visual domain.
- **C3 — *quantity-skew*** (ratio ≥10:1 between largest/smallest client).
- **C4/C5 — synthetic composites** (label+feature; label+feature+quantity).

## Reproducibility

- Environment: `fed_yolo` chains `source` the root `.venv` (→ `/data/ricardo.filho/.venv-fed-yolo`);
  interactive alternative `conda activate fed-yolo`. NIID-Bench uses `conda activate niid-bench`.
  See `docker/` for a container that mirrors this stack.
- Seeds: `{0, 1, 2}`; per-round seed = `seed + 1000·t`.
- Always save `{last,best,round_NNN}.pt` checkpoints and `per_class` in `history.json`.
- Clear the cache before each run: `rm -f experiments/data/auair/*.cache`.

## Risks / dependencies

- **VisDrone setup** (Phase 2) is a prerequisite for everything involving the second dataset — the
  biggest blocker.
- **GPU time:** the Dirichlet matrix (Phase 0) ≈ 6 runs; the multi-detector battery (Phase 3) is the
  most expensive item. Sequence via chains (`set -uo pipefail`, tmux/`nohup`).
- **Local-only runner** (Phase 1) still needs to be written — there is no chain for it.
