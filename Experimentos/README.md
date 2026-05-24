# Experimentos — Pipeline de FL para Multi-UAV

Pipeline experimental da dissertação *"Estratégias de Otimização para
Aprendizado Federado sob Padrões Múltiplos de Assimetria de Dados em Sistemas
Multi-UAV"* (PPGI/UFAM).

Plano detalhado: [`/home/ricardo/.claude/plans/vamos-de-niid-bench-ent-o-reflective-snail.md`](file:///home/ricardo/.claude/plans/vamos-de-niid-bench-ent-o-reflective-snail.md)

## Status atual (2026-05-07)

- ✅ Env conda `niid-bench` instalado (PyTorch 2.3.1 + cu121, GPU OK)
- ✅ NIID-Bench clonado em [`repos/NIID-Bench/`](repos/NIID-Bench/) (branch `ppgi-replication`)
- ✅ Smoke tests CPU e GPU passaram (ver [`notes/setup.md`](notes/setup.md))
- 🟡 Risk-3 baseline (FedAvg homogêneo, 20 rounds) em execução
- 📋 Aguardando: 9 runs de replicação (FedAvg/FedProx/SCAFFOLD × 3 sementes)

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
cd /home/ricardo/Documents/ppgi/Experimentos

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
cd /home/ricardo/Documents/ppgi/Experimentos
python scripts/parse_logs.py        # gera metrics.csv em cada run
python scripts/aggregate.py         # gera runs/_aggregated/replication_table.csv
```

A `aggregate.py` imprime ao final um resumo comparando com a Tabela III do
paper (FedAvg 68,2±0,7; FedProx 67,9±0,7; SCAFFOLD 69,8±0,7). Sucesso =
todos os algoritmos dentro de ±2 pp.

---

## Estrutura

```
env/        Especificação de ambiente conda (niid-bench.yml)
repos/      Forks de NIID-Bench (e Flower como cross-check)
data/       Datasets baixados (CIFAR-10, MNIST)
runs/       Uma pasta por execução
  template_*.sh     ← scripts genéricos para gerar runs com seed parametrizada
  001_smoke_cpu/    ← smoke CPU
  002_smoke_gpu/    ← smoke GPU
  003_*_baseline/   ← Risk-3 IID
  004..012_*/       ← replicação Dir(0,5)
  _aggregated/      ← replication_table.csv (após scripts/aggregate.py)
scripts/    Utilitários
  parse_logs.py     ← experiment_log → metrics.csv
  aggregate.py      ← metrics.csv → replication_table.csv + sumário
  disk_watchdog.sh  ← alerta se /home < 10 GB
analysis/   Notebooks de análise (a criar)
notes/
  setup.md                  ← log de instalação
  smoke_test.md             ← (a criar quando smoke for documentado)
  replication_results.md    ← (a criar após replicação)
```

---

## Hardware-alvo

- GPU: NVIDIA RTX 1000 Ada Laptop, 6 GB VRAM (driver 580 / CUDA 13)
- Compute capability 8.9 (Ada Lovelace)
- 62 GB RAM, 54 GB disco livre (após cleanup)

---

## Próximos passos depois de validada a replicação

1. Portar particionador de Dirichlet de `repos/NIID-Bench/utils.py` para
   `fed_yolo/partitioning/dirichlet.py`
2. Implementar pipeline Flower + YOLOv8 + VisDrone em `fed_yolo/`
3. Rodar FedAvg+YOLOv8 em IID (cenário C0) como sanity
4. Adicionar particionadores quality e feature
5. Bateria experimental completa (cenários C0–C7 × algoritmos × detectores)
