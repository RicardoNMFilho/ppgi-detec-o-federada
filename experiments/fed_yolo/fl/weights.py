"""(De)serialization of the inner PyTorch model weights for Flower.

Bridges the Ultralytics ``YOLO`` model's ``state_dict`` (an ordered mapping) and
Flower's ``NDArrays`` (an ordered list). The order is the ``state_dict``
insertion order and must stay consistent across clients and the server, since the
list is loaded back by position with ``strict=True``.
"""
from collections import OrderedDict

import torch
from flwr.common import NDArrays
from ultralytics import YOLO


def get_params(model: YOLO) -> NDArrays:
    """Pega state_dict do modelo PyTorch interno como lista de numpy."""
    sd = model.model.state_dict()
    return [v.detach().cpu().numpy() for v in sd.values()]


def set_params(model: YOLO, parameters: NDArrays) -> None:
    """Carrega lista de numpy de volta no state_dict."""
    sd = model.model.state_dict()
    new_sd = OrderedDict()
    for (k, _), v in zip(sd.items(), parameters):
        new_sd[k] = torch.tensor(v)
    model.model.load_state_dict(new_sd, strict=True)
