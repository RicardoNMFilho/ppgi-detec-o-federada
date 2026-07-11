#!/usr/bin/env bash
# Prints a short environment banner (torch + GPU visibility) then execs the
# given command (defaults to an interactive bash).
set -e

echo "=================================================================="
echo " FL Multi-UAV container — AU-AIR / YOLOv8 + Flower"
echo "=================================================================="
python - <<'PY'
import torch
ok = torch.cuda.is_available()
dev = torch.cuda.get_device_name(0) if ok else "CPU (no GPU visible)"
print(f"  torch {torch.__version__}  |  CUDA available: {ok}  |  {dev}")
if not ok:
    print("  [warn] No GPU visible. Start with '--gpus all' (docker run) or")
    print("         the compose GPU config, and install nvidia-container-toolkit.")
PY
echo "  repo   : /workspace   (bind-mounted)"
echo "  dataset: /data/auair  (bind-mounted; see docker/README.md)"
echo "------------------------------------------------------------------"

exec "$@"
