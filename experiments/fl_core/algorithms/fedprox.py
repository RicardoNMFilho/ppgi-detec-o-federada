"""FedProx (Li et al. 2020) - https://arxiv.org/abs/1812.06127

Termo proximal (mu/2)||w - w_t||^2 adicionado à loss local.

Funções aqui são PURAS (não dependem de framework). A instalação efetiva do
termo na loss do trainer fica em cada `<projeto>/fl/<framework>_glue.py`:
  - Ultralytics: monkey-patch de `model.model.loss`
  - torchvision/raw: adicionar `compute_proximal_term(...)` ao `loss` antes
    de `loss.backward()` no train loop
  - HuggingFace: TrainerCallback.on_pre_optimizer_step

Conferência com NIID-Bench (experiments.py:225-295):
    fed_prox_reg = Σ_p (mu / 2) * torch.norm(p - w_global_p)**2
    loss += fed_prox_reg
"""
from typing import Dict

import torch
import torch.nn as nn


def capture_global_snapshot(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Captura w_t como dict {name: clone()} a partir dos named_parameters
    do modelo. Deve ser chamado APÓS o cliente carregar os pesos globais
    recebidos do servidor.

    Args:
        model: modelo (nn.Module) já com pesos globais carregados.

    Returns:
        dict mapeando nome do parâmetro para tensor clonado e detached.
    """
    return {name: p.detach().clone() for name, p in model.named_parameters()}


def compute_proximal_term(
    model: nn.Module,
    w_global: Dict[str, torch.Tensor],
    mu: float,
) -> torch.Tensor:
    """Calcula (mu/2) * Σ_p ||p - w_global_p||^2 sobre todos os
    named_parameters do modelo. Retorna escalar pronto pra somar na loss.

    Args:
        model: modelo em treinamento (parâmetros vivos, com requires_grad).
        w_global: snapshot retornado por `capture_global_snapshot()`.
        mu: coeficiente proximal.

    Returns:
        Tensor escalar no device do primeiro parâmetro do modelo.
    """
    device = next(model.parameters()).device
    prox = torch.zeros((), device=device)
    for name, p in model.named_parameters():
        if name in w_global:
            prox = prox + ((p - w_global[name]) ** 2).sum()
    return (mu / 2.0) * prox
