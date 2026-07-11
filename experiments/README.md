# experimentos — Pipeline de FL para Multi-UAV

Pipeline experimental da dissertação *"Estratégias de Otimização para
Aprendizado Federado sob Padrões Múltiplos de Assimetria de Dados em Sistemas
Multi-UAV"* (PPGI/UFAM).

## Estrutura (após reorg 2026-05)

```
experiments/
├── fl_core/algorithms/          # Algoritmos model-agnostic (fedavg/fedprox/scaffold/fednova)
├── data/
│   ├── auair/
│   │   ├── images/, labels/, raw/    # symlinks para /data/.../auair/
│   │   ├── train.txt, val.txt, test.txt, warmup.txt
│   │   ├── auair_meta.csv, frame_telemetry.csv
│   │   ├── partitioning/             # dirichlet.py, natural.py, auair_*.py
│   │   └── partitions/<exp>/client_<k>/train.txt
│   └── visdrone/
├── analysis/                    # Métricas + plots cross-detector
│   ├── compute_feature_skew_embeddings.py
│   ├── partition_metrics.py, plot_*.py
│   └── cache/                       # embeddings.npy, feature_skew_w1.csv
├── detectors/                   # Setup de detectores não-YOLO
│   ├── fasterrcnn/, visdrone_setup/
├── fed_yolo/                    # YOLOv8-specific glue
│   ├── fl/
│   │   ├── fed_avg.py (driver Flower)
│   │   ├── ultralytics_glue.py (Ultralytics ↔ fl_core)
│   │   ├── chains/             # K8_natural.sh, K8_dirichlet.sh, K8_fednova.sh, K8_scaffold_validation.sh
│   │   └── partitions/<exp>/client_<k>/data.yaml (apenas YAML)
│   ├── configs/                 # auair.yaml, auair_warmup.yaml, auair_smoke.yaml
│   ├── runs/{fl_runs,fl_work}/
│   └── scripts/                 # auair2yolo.py, baseline_centralized.py, plot_fl_3way_crossregime.py
├── runs/                        # NIID-Bench replicação (CIFAR-10)
│   ├── 001_smoke_cpu/, 002_smoke_gpu/, 003_fedavg_homo_baseline/
│   ├── template_{fedavg,fedprox,scaffold}.sh
│   └── _aggregated/
├── scripts/                     # NIID-Bench helpers (parse_logs.py, aggregate.py, ...)
└── notes/setup.md
```

Duas pipelines paralelas: **NIID-Bench** (CIFAR-10, env `niid-bench`) sob `runs/` e **projeto** (Flower+YOLOv8 em AU-AIR, env `fed-yolo`) sob `fed_yolo/`.

---

## Como executar uma run

Cada experimento da replicação roda **independentemente**. Você decide quando
disparar o próximo. Tempo médio por run: **~5 h** na RTX 1000 Ada (≈10 epochs ×
50 rounds × 10 clientes em CIFAR-10).

### Pré-requisito: ative o env

```bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate niid-bench
```

### Rodar uma run individual

```bash
cd /home/ricardo.filho/workspace/ppgi-detec-o-federada/experimentos

# FedAvg semente 0
bash runs/template_fedavg.sh 0

# FedProx semente 1
bash runs/template_fedprox.sh 1

# SCAFFOLD semente 2 (cuidado com OOM em 6 GB VRAM)
bash runs/template_scaffold.sh 2
```

### Rodar tudo de uma vez (não recomendado neste hardware)

```bash
bash run_replication.sh   # 9 runs sequenciais, ~50 h
```

### Rodar em tmux para sobreviver à desconexão

```bash
tmux new -s repl
# dentro do tmux:
bash runs/template_fedavg.sh 0
# Ctrl+B D para desanexar; retornar com: tmux attach -t repl
```

### Watchdog de disco em pane separado

```bash
tmux new -s watchdog
bash scripts/disk_watchdog.sh
```

---

## Mapa de runs

| ID | Script | Algoritmo | Seed | ETA |
|---|---|---|---|---|
| 003 | `runs/003_fedavg_homo_baseline/cmd.sh` | FedAvg IID | 0 | ~2 h (Risk-3) |
| 004 | `bash runs/template_fedavg.sh 0` | FedAvg | 0 | ~5 h |
| 005 | `bash runs/template_fedavg.sh 1` | FedAvg | 1 | ~5 h |
| 006 | `bash runs/template_fedavg.sh 2` | FedAvg | 2 | ~5 h |
| 007 | `bash runs/template_fedprox.sh 0` | FedProx | 0 | ~5 h |
| 008 | `bash runs/template_fedprox.sh 1` | FedProx | 1 | ~5 h |
| 009 | `bash runs/template_fedprox.sh 2` | FedProx | 2 | ~5 h |
| 010 | `bash runs/template_scaffold.sh 0` | SCAFFOLD | 0 | ~6 h |
| 011 | `bash runs/template_scaffold.sh 1` | SCAFFOLD | 1 | ~6 h |
| 012 | `bash runs/template_scaffold.sh 2` | SCAFFOLD | 2 | ~6 h |

---

## Após terminar um run

Não precisa fazer nada manualmente — cada run cria sua pasta com
`stdout.log`, `experiment_log-*.log`, `cmd.sh`, `git_sha.txt` e os
checkpoints.

Quando tiver vários runs prontos, **agregue**:

```bash
cd /home/ricardo.filho/workspace/ppgi-detec-o-federada/experimentos
python scripts/parse_logs.py        # gera metrics.csv em cada run
python scripts/aggregate.py         # gera runs/_aggregated/replication_table.csv
```

A `aggregate.py` imprime ao final um resumo comparando com a Tabela III do
paper (FedAvg 68,2±0,7; FedProx 67,9±0,7; SCAFFOLD 69,8±0,7). Sucesso =
todos os algoritmos dentro de ±2 pp.

---

## Pipeline projeto (Flower + YOLOv8)

Entry-point: [fed_yolo/fl/fed_avg.py](fed_yolo/fl/fed_avg.py).
Chains: [fed_yolo/fl/chains/](fed_yolo/fl/chains/).

```bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate fed-yolo
cd /home/ricardo.filho/workspace/ppgi-detec-o-federada/experiments/fed_yolo
MODE=log nohup bash fl/chains/K8_scaffold_validation.sh > runs/fl_runs/chain_K8_scaffold.log 2>&1 &
```

Algoritmos suportados: `fedavg`, `fedprox`, `scaffold`, `fednova` (módulos em [fl_core/algorithms/](fl_core/algorithms/); cola Ultralytics em [fed_yolo/fl/ultralytics_glue.py](fed_yolo/fl/ultralytics_glue.py)). Para portar a outro detector: criar `experiments/detectors/<x>/<x>_glue.py` análogo, reusando `fl_core` sem alteração.

Cada run grava em `fed_yolo/runs/fl_runs/<NAME>/`:
- `history.json` — mAP50/mAP50-95/precision/recall + per-class por round
- `weights/{last.pt, best.pt, round_NNN.pt}` — checkpoints com state_dict cru (BN preservado)
- `experiment_arguments-*.json` — args do run
- `metrics.csv` — métricas server-side

## Hardware

- Workstation: GPU GTX 1080 Ti 11 GB (compute 6.1), Linux 5.15
