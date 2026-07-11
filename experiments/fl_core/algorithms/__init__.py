"""Algoritmos de Aprendizado Federado independentes de framework.

Cada módulo expõe funções puras (matemática + I/O em disco) que operam sobre
`torch.nn.Module` e dicts de tensores. A integração com um trainer específico
(Ultralytics, torchvision, HuggingFace) acontece em `<projeto>/fl/*_glue.py`.

Adicionando um novo algoritmo:
  1. Criar fl_core/algorithms/<novo>.py com funções puras
  2. Adicionar a SUPPORTED abaixo
  3. Em cada projeto-cliente, adicionar a cola no <framework>_glue.py
  4. Registrar a opção no dispatch do driver (fed_avg.py)
"""

from . import fedavg, fedprox, scaffold, fednova, moon

SUPPORTED = ["fedavg", "fedprox", "scaffold", "fednova", "moon"]

__all__ = ["fedavg", "fedprox", "scaffold", "fednova", "moon", "SUPPORTED"]
