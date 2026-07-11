"""SCAFFOLD (Karimireddy et al. 2020) - https://arxiv.org/abs/1910.06378

Variáveis de controle c_k (cliente) e c_global corrigem o client drift.
Funções aqui são PURAS (operam em nn.Module e dicts de tensores). A integração
com o train loop fica no glue de cada framework:
  - Ultralytics: callback on_train_batch_end chama `apply_correction_inplace`
                 a cada batch usando o lr atual do optimizer (warmup+decay),
                 e acumula Σ_t η_t para o denominador da Option II
  - torchvision/raw: chamar `apply_correction_inplace` após `optimizer.step()`
  - HuggingFace: TrainerCallback.on_pre_optimizer_step

Conferência com NIID-Bench (experiments.py:297-377 + 638-689 + 986-1047).

Convenções:
  - Correção pós-step com η_t = lr corrente do optimizer (NÃO atravessa
    momentum buffer; o cliente em NIID-Bench tem lr constante, nós passamos
    o lr efetivo do batch porque Ultralytics aplica warmup + decay)
  - Iteração sobre params + BN float buffers; LongTensor pulado
  - c_k update via Option II generalizada para lr variável:
        c_new = c_local - c_global + (w_g - w_l) / Σ_t η_t
    quando η constante, Σ_t η_t = cnt * η (NIID-Bench original)
  - c_global update: c += (S/N) * mean(delta_c)

I/O em disco:
  - load_or_init_c_k(path, model) / save_c_k(path, c_k)
  - load_or_init_c_global(path, model) / save_c_global(path, c_global)
"""
import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn


# ============================================================
# Inicialização e I/O em disco (puramente PyTorch + filesystem)
# ============================================================

def init_state_zeros(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Cria dict com tensores zerados na mesma estrutura do state_dict,
    sempre em CPU. Usado para inicializar c_k e c_global na primeira rodada."""
    return {
        k: torch.zeros_like(v, device="cpu")
        for k, v in model.state_dict().items()
    }


def load_or_init_c_k(path: Path, model: nn.Module) -> Dict[str, torch.Tensor]:
    """Carrega c_k de disco ou inicializa em zeros se o arquivo não existe."""
    if path.exists():
        return torch.load(path, map_location="cpu")
    return init_state_zeros(model)


def load_or_init_c_global(path: Path, model: nn.Module) -> Dict[str, torch.Tensor]:
    """Carrega c_global de disco ou inicializa em zeros se o arquivo não existe."""
    if path.exists():
        return torch.load(path, map_location="cpu")
    return init_state_zeros(model)


def save_c_k(path: Path, c_k: Dict[str, torch.Tensor]) -> None:
    """Persiste c_k em CPU (portabilidade entre execuções)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({n: v.cpu() for n, v in c_k.items()}, path)


def save_c_global(path: Path, c_global: Dict[str, torch.Tensor]) -> None:
    """Persiste c_global em CPU."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({n: v.cpu() for n, v in c_global.items()}, path)


# ============================================================
# Núcleo matemático (puramente PyTorch)
# ============================================================

def apply_correction_inplace(
    model: nn.Module,
    c_k: Dict[str, torch.Tensor],
    c_global: Dict[str, torch.Tensor],
    lr: float,
) -> None:
    """Aplica a correção SCAFFOLD pós optimizer.step() — IN-PLACE no modelo:

        p ← p - lr * (c_global - c_k)

    para cada parâmetro/buffer float do state_dict. LongTensor
    (num_batches_tracked) é pulado para evitar dtype mismatch.

    Reproduz NIID-Bench (experiments.py:347-350) exatamente, com a diferença
    de que aqui usamos `.data.sub_(...)` em vez de `state_dict()` +
    `load_state_dict()` por eficiência.
    """
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in c_k and name in c_global:
                cg = c_global[name].to(p.device)
                ck = c_k[name].to(p.device)
                p.data.sub_(lr * (cg - ck))
        for name, b in model.named_buffers():
            if name in c_k and name in c_global and b.dtype.is_floating_point:
                cg = c_global[name].to(b.device)
                ck = c_k[name].to(b.device)
                b.data.sub_(lr * (cg - ck))


def update_c_k_option_ii(
    model: nn.Module,
    c_k: Dict[str, torch.Tensor],
    c_global: Dict[str, torch.Tensor],
    w_global_state: Dict[str, torch.Tensor],
    sum_lr: float,
) -> Dict[str, torch.Tensor]:
    """Atualiza c_k via Option II após o treino local, generalizada para
    lr variável.

    Fórmula NIID-Bench (experiments.py:359-364) com lr constante:
        c_new[key] = c_local - c_global + (w_global - net) / (cnt * lr)

    Generalização do Karimireddy 2020 (Apêndice B) para η_t variável,
    derivada de  w_local = w_global - Σ_t η_t·(∇L_t + c_global - c_k):
        c_new[key] = c_local - c_global + (w_global - net) / Σ_t η_t

    Quando η_t = η constante, Σ_t η_t = cnt * η — recai na fórmula original.
    Para Ultralytics com warmup + cosine decay, o glue acumula Σ_t η_t no
    callback e passa aqui.

    Iteração sobre state_dict completo. Para chaves não-float
    (num_batches_tracked), c_new é mantido igual ao c_k anterior — na
    referência o resultado seria zero porque o buffer não muda durante
    backward.

    Returns:
        Novo c_k (dict) — chamador é responsável por persistir via `save_c_k()`.
    """
    denom = max(1e-12, sum_lr)
    sd_local = model.state_dict()
    c_k_new: Dict[str, torch.Tensor] = {}
    for key, p in sd_local.items():
        if key in c_k and key in c_global:
            if p.dtype.is_floating_point:
                wg = w_global_state[key].to(p.device)
                ck = c_k[key].to(p.device)
                cg = c_global[key].to(p.device)
                update = (wg - p.detach()) / denom
                c_k_new[key] = ck - cg + update
            else:
                # LongTensor (num_batches_tracked): mantém valor anterior
                c_k_new[key] = c_k[key].clone()
        else:
            c_k_new[key] = (
                torch.zeros_like(p, dtype=torch.float32)
                if p.dtype.is_floating_point
                else torch.zeros_like(p)
            )
    return c_k_new


def compute_delta_c(
    c_k_new: Dict[str, torch.Tensor],
    c_k_old: Dict[str, torch.Tensor],
) -> Dict[str, np.ndarray]:
    """Retorna delta_c = c_new - c_old como dict de numpy (em float, mesmo
    para chaves LongTensor). Pronto para enviar como metric do Flower via
    pickle."""
    return {
        n: (c_k_new[n].cpu().float() - c_k_old[n].cpu().float()).numpy()
        for n in c_k_new
    }


def encode_delta_c_metric(delta_c: Dict[str, np.ndarray]) -> bytes:
    """Serializa delta_c pra enviar como metric do Flower (campo bytes)."""
    return pickle.dumps(delta_c)


def decode_delta_c_metric(blob: bytes) -> Dict[str, np.ndarray]:
    """Desserializa delta_c recebido como metric do Flower."""
    return pickle.loads(blob)


# ============================================================
# Lado servidor: agregação de delta_c em c_global
# ============================================================

def aggregate_delta_c_into_c_global(
    deltas: list,
    c_global: Dict[str, torch.Tensor],
    n_participating: int,
    n_total: int,
) -> Dict[str, torch.Tensor]:
    """Agrega lista de delta_c dos clientes e retorna o novo c_global.

    Fórmula (NIID-Bench experiments.py:680-689):
        c_global += (S/N) * mean(delta_c)
                  = (1/N) * Σ delta_c   (com participação total S=N)

    Args:
        deltas: lista de dicts {name: numpy array} (um por cliente que respondeu).
        c_global: c_global atual (mutado e retornado).
        n_participating: S = clientes que responderam nesta rodada.
        n_total: N = total de clientes (denominador da fórmula).

    Returns:
        c_global atualizado (mesmo objeto, mutado). Chamador persiste via
        `save_c_global()`.
    """
    if not deltas:
        return c_global
    for k in c_global:
        # Skip non-float keys (num_batches_tracked): mantém LongTensor inalterado.
        # update_c_k_option_ii já mantém c_k_new[num_batches_tracked] = c_k_old,
        # então delta = 0 e nada precisa ser somado.
        if not c_global[k].dtype.is_floating_point:
            continue
        # np.asarray blinda contra collapse para escalar quando d[k] é 0-d.
        avg_dc = np.asarray(np.mean([d[k] for d in deltas if k in d], axis=0))
        c_global[k] = c_global[k] + (n_participating / n_total) * torch.from_numpy(avg_dc)
    return c_global
