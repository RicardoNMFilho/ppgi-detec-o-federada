"""MOON (Li, He & Song, CVPR 2021) - https://arxiv.org/abs/2103.16257

Model-contrastive federated learning: adiciona um termo InfoNCE à loss local
para puxar a representação intermediária do cliente para perto da do modelo
global e empurrá-la para longe da representação do cliente no round anterior.

Funções aqui são PURAS (operam em representações arbitrárias). A integração
com o trainer de cada framework fica em `<projeto>/fl/<framework>_glue.py`:
  - Ultralytics: forward hook em layer do backbone (e.g., SPPF) captura
    representação `z`; monkey-patch de `model.model.loss` adiciona o termo
    contrastivo. Glue mantém 3 modelos vivos (atual, global frozen, prev
    cliente frozen) e faz 3 forwards por batch.
  - torchvision/raw: chamar `compute_contrastive_loss(...)` no train loop
    após extrair manualmente z_local/z_global/z_prev.

Conferência com MOON oficial (main.py:294-315):

    _, pro1, out = net(x)                   # representação local atual
    _, pro2, _   = global_net(x)            # representação global
    posi = cos(pro1, pro2)
    logits = posi.reshape(-1, 1)
    for previous_net in previous_nets:
        _, pro3, _ = previous_net(x)        # representação prev cliente
        nega = cos(pro1, pro3)
        logits = torch.cat((logits, nega.reshape(-1, 1)), dim=1)
    logits /= temperature
    labels = torch.zeros(x.size(0)).long()  # positivo é a classe 0
    loss2 = mu * criterion(logits, labels)  # CrossEntropyLoss
    loss  = loss1 + loss2

Parâmetros padrão (MOON original): mu=1 (ou 5), T=0.5, projection_dim=256,
model_buffer_size=1 (1 prev por cliente).

Round 1: prev não existe ainda. Convenção: usar o próprio global como prev
→ posi == nega → softmax(logits/T) → [0.5, 0.5] → CE → log(2). Gradiente
desse termo é 0 wrt parâmetros do net (posi e nega têm gradiente igual e
opposite signs no softmax simétrico → cancelam). Aceitável.
"""
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Núcleo matemático (puramente PyTorch)
# ============================================================

def compute_contrastive_loss(
    z_local: torch.Tensor,
    z_global: torch.Tensor,
    z_prev: torch.Tensor,
    mu: float,
    temperature: float,
) -> torch.Tensor:
    """Termo contrastivo MOON (InfoNCE com 1 positivo + 1 negativo).

    Args:
        z_local : representação do modelo local atual, shape (B, D).
        z_global: representação do modelo global (frozen no round t), (B, D).
        z_prev  : representação do modelo local cliente do round t-1
                  (frozen), (B, D). No round 1, passar `z_global` aqui faz
                  o termo virar log(2) com gradiente ≈ 0.
        mu      : peso do termo contrastivo na loss total.
        temperature: T no softmax (default MOON: 0.5).

    Returns:
        Tensor escalar pronto pra somar à loss principal (já multiplicado
        por mu).

    Reproduz MOON main.py:294-315 exatamente: cos similarity, logits =
    [posi, nega] / T, CE com label 0 (positivo).
    """
    posi = F.cosine_similarity(z_local, z_global, dim=-1)  # (B,)
    nega = F.cosine_similarity(z_local, z_prev, dim=-1)    # (B,)
    logits = torch.stack([posi, nega], dim=1) / temperature  # (B, 2)
    labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
    return mu * F.cross_entropy(logits, labels)


def pool_to_vector(features: torch.Tensor) -> torch.Tensor:
    """Global average pool sobre um feature map (B, C, H, W) → (B, C).

    Helper para extrair a "representação" a partir do output de uma camada
    convolucional do backbone (e.g., output do SPPF do YOLOv8). Análoga à
    projeção que o MOON original aplica antes do head de classificação.
    """
    if features.dim() != 4:
        raise ValueError(f"esperado feature map (B,C,H,W); recebi {tuple(features.shape)}")
    return F.adaptive_avg_pool2d(features, 1).flatten(1)


# ============================================================
# I/O em disco: prev_net por cliente
# ============================================================

def save_prev_net(path: Path, model: nn.Module) -> None:
    """Persiste state_dict do modelo do cliente no fim do round, para uso
    como `previous_net` no próximo round (z_prev).

    Salva em CPU pra portabilidade e independência de device entre rounds.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {k: v.detach().cpu() for k, v in model.state_dict().items()},
        path,
    )


def load_prev_net(
    path: Path,
    template: nn.Module,
) -> Optional[Dict[str, torch.Tensor]]:
    """Carrega state_dict salvo previamente, ou retorna None se não existe.

    Args:
        path: caminho do .pt.
        template: modelo usado só pra fornecer device padrão se necessário
                  (não modificado).

    Returns:
        Dict state_dict carregado em CPU, ou None se arquivo ausente.
    """
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu")
