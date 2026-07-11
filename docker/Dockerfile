# FL Multi-UAV — reproducible environment for the AU-AIR / YOLOv8 + Flower
# pipeline (experiments/fed_yolo). Mirrors the working host venv:
#   Python 3.10, torch 2.3.1+cu121, torchvision 0.18.1+cu121,
#   ultralytics 8.4.53, flwr 1.30.0 (ray simulation).
#
# torch/torchvision come from the base image (cu121); the rest is pinned in
# requirements.txt and installed into the base conda environment.
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/mpl

# System libs: opencv needs libGL/glib; git/wget/unzip/file for data setup.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git wget curl unzip file ca-certificates \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# The repository is bind-mounted at /workspace (see docker-compose.yml).
WORKDIR /workspace/experiments

COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["bash"]
