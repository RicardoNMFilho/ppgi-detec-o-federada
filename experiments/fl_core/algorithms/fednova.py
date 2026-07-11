"""FedNova (Wang et al. 2020) - https://arxiv.org/abs/2007.07481

"Tackling the Objective Inconsistency Problem in Heterogeneous Federated
Optimization". Normaliza as atualizações locais pelo número efetivo de passos
para corrigir o viés introduzido por clientes que treinam quantidades
diferentes de batches (objective inconsistency).

Funções aqui são PURAS (operam em nn.Module, dicts de tensores e arrays
numpy). A integração com o trainer de cada framework fica no glue:
  - Ultralytics: callback on_train_batch_end conta `tau`, finalize_fednova
    calcula a_i e norm_grad
  - torchvision/raw: contagem direta no train loop
  - HuggingFace: TrainerCallback.on_step_end

Conferência com NIID-Bench (experiments.py:379-443 + 699-743 + 1049-1133):

  Client-side (após treinar tau batches com SGD-momentum rho):
      a_i = (tau - rho * (1 - rho^tau) / (1 - rho)) / (1 - rho)
      norm_grad[key] = (w_global[key] - w_local[key]) / a_i

  Server-side (após receber a_i, norm_grad, n_i de cada cliente):
      coeff = Σ a_i * n_i / total_n
      d_total[key] = Σ d_i[key] * n_i / total_n
      w_new[key] = w_global[key] - coeff * d_total[key]

Importante: a agregação FedNova NÃO usa os pesos diretamente dos clientes —
usa apenas norm_grad (transmitido via metric) + os pesos globais retidos no
servidor. A estratégia Flower precisa de aggregate custom.
"""
import pickle
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn


# ============================================================
# Núcleo matemático: a_i e norm_grad (cliente)
# ============================================================

def compute_a_i(tau: int, momentum: float) -> float:
    """Effective number of steps a_i, considerando momentum do SGD.

    Fórmula (NIID-Bench experiments.py:427):
        a_i = (tau - rho * (1 - rho^tau) / (1 - rho)) / (1 - rho)

    Quando rho=0 (SGD vanilla), a_i = tau exato. Para rho > 0, a_i > tau
    porque o momentum amplifica o "passo efetivo" acumulado.

    Args:
        tau: número de batches processados durante o treino local
        momentum: rho do SGD (e.g., 0.9 no NIID-Bench; 0.937 no FedPylot)

    Returns:
        a_i como float.
    """
    if tau <= 0:
        return 1.0
    if abs(momentum) < 1e-9:
        return float(tau)
    if abs(momentum - 1.0) < 1e-9:
        # caso degenerado; cai pra tau
        return float(tau)
    a = (tau - momentum * (1.0 - momentum ** tau) / (1.0 - momentum)) / (1.0 - momentum)
    return float(a)


def compute_norm_grad(
    model: nn.Module,
    w_global_state: Dict[str, torch.Tensor],
    a_i: float,
) -> Dict[str, np.ndarray]:
    """Calcula o gradiente normalizado d_i = (w_global - w_local) / a_i.

    Iteração sobre state_dict completo (params + buffers). Usa
    `torch.true_divide` para garantir saída float mesmo quando as chaves são
    LongTensor (e.g., num_batches_tracked), seguindo NIID-Bench
    (experiments.py:434).

    Returns:
        dict {nome_chave: numpy.ndarray float} pronto para serialização e
        envio via Flower metric.
    """
    sd_local = model.state_dict()
    norm_grad: Dict[str, np.ndarray] = {}
    for key in sd_local:
        if key in w_global_state:
            wg = w_global_state[key].cpu()
            wl = sd_local[key].detach().cpu()
            diff = torch.true_divide(wg.float() - wl.float(), a_i)
            norm_grad[key] = diff.numpy()
    return norm_grad


def encode_norm_grad_metric(norm_grad: Dict[str, np.ndarray]) -> bytes:
    """Serializa norm_grad para envio como metric do Flower."""
    return pickle.dumps(norm_grad)


def decode_norm_grad_metric(blob: bytes) -> Dict[str, np.ndarray]:
    """Desserializa norm_grad recebido como metric do Flower."""
    return pickle.loads(blob)


# ============================================================
# Núcleo matemático: agregação no servidor
# ============================================================

def aggregate_global_update(
    current_global: List[np.ndarray],
    key_order: List[str],
    a_list: List[float],
    d_list: List[Dict[str, np.ndarray]],
    n_list: List[int],
) -> List[np.ndarray]:
    """Calcula o novo conjunto de pesos globais a partir dos contributos dos
    clientes.

    Fórmula (NIID-Bench experiments.py:1098-1127):
        total_n = Σ n_i
        coeff   = Σ a_i * n_i / total_n
        d_total[key] = Σ d_i[key] * n_i / total_n
        w_new[key]   = w_global[key] - coeff * d_total[key]

    Para chaves LongTensor (num_batches_tracked), a referência aplica
    type cast pós-subtração. Aqui retornamos numpy arrays e deixamos o
    chamador decidir o cast quando converter de volta para tensor.

    Args:
        current_global: lista de numpy arrays na ordem do state_dict.
        key_order: lista de nomes na mesma ordem de `current_global`.
        a_list: a_i por cliente.
        d_list: dict de norm_grad por cliente.
        n_list: n_train por cliente.

    Returns:
        Lista de numpy arrays atualizados, mesma ordem de `current_global`.
    """
    total_n = float(sum(n_list))
    if total_n <= 0:
        return current_global

    coeff = sum(a * (n / total_n) for a, n in zip(a_list, n_list))

    # d_total ponderado por n_i/total_n
    d_total: Dict[str, np.ndarray] = {}
    for d, n in zip(d_list, n_list):
        w = n / total_n
        for k, arr in d.items():
            if k in d_total:
                d_total[k] = d_total[k] + w * arr
            else:
                d_total[k] = w * arr.copy()

    new_global: List[np.ndarray] = []
    for i, key in enumerate(key_order):
        if key in d_total:
            # np.asarray blinda contra collapse para scalar quando d_total[key] é 0-d.
            d_arr = np.asarray(d_total[key])
            updated = current_global[i].astype(np.float64) - coeff * d_arr.astype(np.float64)
            new_global.append(np.asarray(updated.astype(current_global[i].dtype)))
        else:
            new_global.append(current_global[i])
    return new_global
