# Docker — reproducible environment for the FL Multi-UAV experiments

This folder provides a GPU-enabled container that reproduces the exact
software stack used by the project's federated pipeline
([`experiments/fed_yolo`](../experiments/fed_yolo)): **Python 3.10,
torch 2.3.1+cu121, torchvision 0.18.1+cu121, ultralytics 8.4.53,
flwr 1.30.0 (ray simulation)**.

The image ships **only the environment**. The code lives in the repo (bind
-mounted) and the **AU-AIR dataset is not bundled** — it is large and
requires registration, so you mount it from the host.

## Prerequisites

- NVIDIA GPU + recent driver on the host.
- [Docker](https://docs.docker.com/engine/install/) with the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  (so `--gpus all` works).
- Docker Compose v2 (`docker compose ...`).

Verify GPU passthrough:

```bash
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

## 1. Build and open a shell

```bash
cd docker
cp .env.example .env          # set AUAIR_DIR to your AU-AIR dataset path
docker compose build
docker compose run --rm fedml # interactive shell; prints torch + GPU banner
```

Inside the container the repo is at `/workspace` (working dir
`/workspace/experiments`) and your dataset at `/data/auair`.

## 2. Get the AU-AIR data ready

The committed partitions and file lists carry the **original author's
absolute host paths**, so pick one of the two paths below.

### A) You already have AU-AIR (YOLO images + labels)

Point `AUAIR_DIR` (host) at a folder that contains `images/` and `labels/`
(YOLO `.txt`), then rewrite the committed paths to the container layout:

```bash
# inside the container
bash docker/setup_paths.sh
```

This repoints the `images/labels/raw` symlinks to `/data/auair` and rewrites
every `data.yaml` and `train/val/test.txt` from the baked-in host prefixes to
the container prefixes (`/workspace`, `/data/auair`). It is idempotent.

### B) Fresh setup from scratch

The repo automates download → YOLO conversion → 70/15/15 split → K=8
partitions. Run it inside the container (uses `gdown`; `AUAIR_DIR` should be an
empty, writable folder):

```bash
# inside the container, from /workspace/experiments
ln -sfn /data/auair/images data/auair/images   # so extraction lands in the mount
ln -sfn /data/auair/labels data/auair/labels
VENV=/opt/conda bash fed_yolo/scripts/setup_auair.sh          # download + YOLO + splits
VENV=/opt/conda bash data/auair/partitioning/gen_K8_partitions.sh  # Dirichlet + natural
```

See [`experiments/README.md`](../experiments/README.md) and
[`experiments/notes/setup.md`](../experiments/notes/setup.md) for details,
and [`experiments/notes/dataset-proprio.md`](../experiments/notes/dataset-proprio.md)
if you want to build your own dataset instead.

## 3. Run an experiment

Single run (Flower driver). `--exp` is a partition folder name; outputs go to
`fed_yolo/runs/fl_runs/<name>/`:

```bash
# inside the container, from /workspace/experiments/fed_yolo
python fl/fed_avg.py \
    --exp natural_bysession_K8 --name fedavg_natbs_demo \
    --algorithm fedavg --rounds 10 --local-epochs 15 \
    --batch 64 --seed 0 --eval-on test
```

Swap `--algorithm` for `fedprox` (`--mu 0.01`), `scaffold`, `fednova`, or
`moon` (`--mu`, `--moon-temperature`).

Full chains (3 algorithms × seeds). They `source $VENV/bin/activate`, so pass
`VENV=/opt/conda`:

```bash
cd /workspace/experiments/fed_yolo
VENV=/opt/conda bash fl/chains/K8_natural.sh
VENV=/opt/conda bash fl/chains/K8_dirichlet_grid.sh   # α∈{0.3,0.5} × seeds
```

Each run writes `experiment_arguments-*.json`, `history.json` (per-round mAP +
`per_class`) and `weights/{last,best,round_NNN}.pt` to its run folder.

## 4. NIID-Bench replication (optional)

The CIFAR-10 sanity pipeline ([`experiments/runs`](../experiments/runs)) uses
the same torch cu121 stack, so it runs in this image too. It needs the vendored
`NIID-Bench/` clone; see [`experiments/notes/setup.md`](../experiments/notes/setup.md).

## Notes and caveats

- **Absolute paths.** The committed `data.yaml`/`*.txt` use host-absolute
  paths; `setup_paths.sh` (option A) or regenerating (option B) is mandatory,
  otherwise Ultralytics won't find the images.
- **Shared memory.** `shm_size: 8gb` is set in compose — ray and the
  dataloaders need it; lower it only if your host is constrained.
- **No dataset in the image.** Keeps the image small and avoids redistributing
  AU-AIR; mount it via `AUAIR_DIR`.
- **CPU-only.** The container still starts without a GPU (the banner warns),
  but training is impractically slow — use a GPU host.
- **Pins.** `requirements.txt` mirrors the working host venv exactly; torch/
  torchvision come from the base image and must not be reinstalled.
