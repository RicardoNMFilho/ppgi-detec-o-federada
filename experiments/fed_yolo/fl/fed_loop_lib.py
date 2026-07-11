"""Helpers for the Flower-free federated loop (``fed_loop.py``).

Loss hooks, client discovery, and the numpy weighted-average aggregation used by
the direct loop. Kept separate from the Flower driver: this path re-implements
FedProx/SCAFFOLD inline (via Ultralytics ``on_pretrain_routine_end`` callbacks)
and aggregates state_dicts as name->numpy dicts, independent of ``fl_core``.
"""
from typing import Callable, Dict, List

import numpy as np
import torch
from ultralytics import YOLO


# ============================================================
# Hooks de loss (FedProx, SCAFFOLD)
# ============================================================

def make_fedprox_hook(w_global: Dict[str, torch.Tensor], mu: float) -> Callable:
    """Retorna um callback Ultralytics que monkeypatch trainer.model.loss
    adicionando o termo proximal (mu/2)||w - w_global||^2."""
    def hook(trainer):
        orig_loss = trainer.model.loss

        def loss_with_prox(batch, preds=None):
            base, items = orig_loss(batch, preds)
            prox = base.new_zeros(())
            for name, p in trainer.model.named_parameters():
                if name in w_global:
                    wg = w_global[name].to(p.device)
                    prox = prox + ((p - wg) ** 2).sum()
            return base + (mu / 2.0) * prox, items

        trainer.model.loss = loss_with_prox
    return hook


def make_scaffold_hook(c_k: Dict[str, torch.Tensor],
                       c_global: Dict[str, torch.Tensor]) -> Callable:
    """Callback que adiciona termo linear <c_global - c_k, w> à loss local."""
    def hook(trainer):
        orig_loss = trainer.model.loss

        def loss_with_scaffold(batch, preds=None):
            base, items = orig_loss(batch, preds)
            corr = base.new_zeros(())
            for name, p in trainer.model.named_parameters():
                if name in c_k and name in c_global:
                    delta = (c_global[name].to(p.device)
                             - c_k[name].to(p.device)).detach()
                    corr = corr + (delta * p).sum()
            return base + corr, items

        trainer.model.loss = loss_with_scaffold
    return hook


# ============================================================
# Cliente: um dicionário, sem classe
# ============================================================

def load_clients(exp_dir) -> List[Dict]:
    clients = []
    for cdir in sorted(exp_dir.glob("client_*")):
        cid = int(cdir.name.split("_")[1])
        data_yaml = cdir / "data.yaml"
        n_train = sum(1 for ln in (cdir / "train.txt").open() if ln.strip())
        clients.append({"cid": cid, "data_yaml": data_yaml, "n_train": n_train})
    return clients


# ============================================================
# (De)serialização e agregação
# ============================================================

def state_to_numpy(state: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy() for k, v in state.items()}


def aggregate_fedavg(client_states: List[Dict[str, np.ndarray]],
                     client_sizes: List[int]) -> Dict[str, np.ndarray]:
    """Média ponderada por n_train. Acumulado em float64 p/ estabilidade."""
    total = sum(client_sizes)
    weights = [s / total for s in client_sizes]
    keys = client_states[0].keys()
    agg = {}
    for k in keys:
        ref = client_states[0][k]
        if ref.dtype.kind in "iu":  # ints (não fazer média de buffers int)
            agg[k] = client_states[0][k].copy()
        else:
            acc = np.zeros_like(ref, dtype=np.float64)
            for w, cs in zip(weights, client_states):
                acc += w * cs[k].astype(np.float64)
            agg[k] = acc.astype(ref.dtype)
    return agg


def install_global_weights(model: YOLO, global_np: Dict[str, np.ndarray]) -> None:
    """Carrega global_np (dict de numpy) em model.model.state_dict()."""
    sd = model.model.state_dict()
    new_sd = {}
    for k in sd:
        v = global_np[k]
        new_sd[k] = torch.from_numpy(v).to(sd[k].device).to(sd[k].dtype)
    model.model.load_state_dict(new_sd, strict=True)
