# Federated Object Detection for Multi-UAV Systems under Composite Data Asymmetry

Research monorepo for Ricardo Nogueira Miranda Filho's Master's work at the Graduate Program in
Informatics (PPGI), Institute of Computing (IComp), Federal University of Amazonas (UFAM), advised
by Prof. Rosiane de Freitas Rodrigues. The work is carried out within the **EVAAT-GCN** project
(*Swarm of Autonomous Aerial and Ground Vehicles: Guidance, Control and Navigation*) at the Military
Institute of Engineering (IME), supported by FACC.

The research studies **Federated Learning (FL) for on-board object detection on UAV swarms under
multiple, simultaneous patterns of data asymmetry**. Its central contribution is the **natural
per-flight-session partitioning**: each federated client is one drone contributing a full capture
session, which induces label-, feature- and quantity-skew at once — a form of composite
heterogeneity that the dominant synthetic (Dirichlet) benchmarks do not reproduce.

## Key finding

The relative ordering of the canonical FL baselines **depends on the partition regime**. On AU-AIR
(K=8, YOLOv8-nano, 3 seeds), SCAFFOLD leads under the natural per-flight partition
(+2.16 ± 0.23 pp over FedAvg) but is matched by FedAvg under Dirichlet α=0.5 and degrades under
severe label-skew (α=0.3). The two regimes are nearly orthogonal in skew space (the natural one
reaches ~6× higher feature-skew). Recommendations drawn from synthetic benchmarks therefore do not
transfer directly to a real swarm.

## Repository layout

| Path | Contents |
|---|---|
| [`experiments/`](experiments/) | FL experimental pipeline (Python/shell). Two pipelines: the project's Flower + YOLOv8 pipeline ([`fed_yolo/`](experiments/fed_yolo/)) and the NIID-Bench replication ([`runs/`](experiments/runs/)). Also model-agnostic algorithm math ([`fl_core/`](experiments/fl_core/)), datasets and partitioners ([`data/`](experiments/data/)), and analysis/figure scripts ([`analysis/`](experiments/analysis/)). |
| [`manuscripts/`](manuscripts/) | LaTeX sources. `dissertation/` (qualifying-exam text), `papers/` (`eniac2026`, `kdmile2026`, `sbesc2026`), `references/` (reviewed papers, not versioned), `examples/` (templates and samples). |
| [`presentation/`](presentation/) | Qualification-defense slides (Beamer). |
| [`reports/`](reports/) | Monthly activity reports for the fellowship (`reports.tex` → `reports.pdf`). |
| [`docker/`](docker/) | Reproducible GPU environment for the experiments. |
| `MOON/`, `NIID-Bench/` | Vendored upstream clones used by the replication (not versioned; clone them yourself). |
| [`ROADMAP.md`](ROADMAP.md) | Prioritized plan of the remaining experiments. |

## The FL pipeline

The project pipeline federates a **YOLOv8-nano** detector over **AU-AIR** with **Flower** in
simulation, comparing **FedAvg, FedProx, SCAFFOLD** (and FedNova/MOON) across two partition regimes:
synthetic Dirichlet and natural per-flight session. Heterogeneity is characterized along three
dimensions — label-skew (mean KL), feature-skew (Wasserstein-1 over image embeddings) and
quantity-skew (coefficient of variation).

Entry point: [`experiments/fed_yolo/fl/fed_avg.py`](experiments/fed_yolo/fl/fed_avg.py)
(`--exp --rounds --local-epochs --batch --algorithm --seed --eval-on`). Batteries are driven by the
chains in [`experiments/fed_yolo/fl/chains/`](experiments/fed_yolo/fl/chains/). Each run writes
`config.json`, `history.json` (per-round mAP + `per_class`) and checkpoints to its run folder.

## Getting started

### Experiments

The pipeline needs AU-AIR (YOLO format) and a CUDA environment (torch 2.3.1+cu121, ultralytics,
flwr). The simplest route is the container:

```bash
cd docker
cp .env.example .env          # point AUAIR_DIR at your AU-AIR dataset
docker compose build
docker compose run --rm fedml
```

Then, inside the container (see [`docker/README.md`](docker/README.md) and
[`experiments/README.md`](experiments/README.md)):

```bash
# single run
python fl/fed_avg.py --exp natural_bysession_K8 --name scaffold_natbs \
    --algorithm scaffold --rounds 10 --local-epochs 15 --batch 64 --seed 0 --eval-on test
# full Dirichlet grid (3 seeds)
VENV=/opt/conda bash fl/chains/K8_dirichlet_grid.sh
```

### LaTeX documents

Each LaTeX sub-project builds with the standard `pdflatex → bibtex → pdflatex ×2` cycle (the reports
use `xelatex`). For example:

```bash
cd manuscripts/papers/sbesc2026
pdflatex -interaction=nonstopmode paper.tex && bibtex paper && pdflatex paper.tex && pdflatex paper.tex
```

## Publications and artifacts

Derived from this work: a submission to **ENIAC 2026**, and papers written for **KDMILE 2026** and
**SBESC 2026** (Embedded Artificial Intelligence track), all under `manuscripts/papers/`. The
qualifying-exam text and defense slides are in `manuscripts/dissertation/` and `presentation/`.

## Notes

- Model weights, dataset images, run outputs, caches and the reference-paper PDFs are not versioned
  (see [`.gitignore`](.gitignore)); results are traceable through the per-run `history.json`.
- Datasets (AU-AIR, VisDrone-DET) are external; see [`experiments/notes/`](experiments/notes/).
