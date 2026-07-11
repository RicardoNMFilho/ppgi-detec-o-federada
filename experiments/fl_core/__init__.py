"""fl_core: lógica de algoritmos de Aprendizado Federado independente de modelo
e de framework de treino.

Cada módulo de `fl_core/algorithms/` expõe funções puras que operam sobre
torch.nn.Module e dicts de tensores. NÃO conhecem YOLO, Ultralytics,
torchvision, HuggingFace etc.

Para usar em um detector específico:
  - Criar um módulo `<projeto>/fl/<framework>_glue.py` que importa de
    `fl_core.algorithms.*` e adapta para o trainer alvo (callbacks do
    Ultralytics, hooks no train loop do torchvision, TrainerCallback do
    HuggingFace, etc.).

Algoritmos suportados:
  - fedavg   : média ponderada padrão (default do Flower; sem hooks)
  - fedprox  : termo proximal (mu/2)||w-w_t||^2 na loss local
  - scaffold : variáveis de controle c_k, c_global; correção pós-step
  - fedbn    : BN local persistente por cliente

Referência base: NIID-Bench (Li et al. 2022) -
  https://github.com/Xtra-Computing/NIID-Bench
"""

from . import algorithms

__all__ = ["algorithms"]
