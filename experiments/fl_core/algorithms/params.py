"""Default hyperparameters per FL algorithm.

Each algorithm owns its parameters in a separate dict here, so the algorithms
stay fully decoupled: no knob is shared across algorithms. FedProx's ``mu`` and
MOON's ``mu`` are distinct entries (different papers, different meaning), not the
same flag. Values follow the original papers.

- FedAvg (McMahan et al. 2017): parameter-free.
- FedProx (Li et al. 2020): ``mu`` = proximal coefficient.
- SCAFFOLD (Karimireddy et al. 2020): parameter-free here (Option II update).
- FedNova (Wang et al. 2020): parameter-free (normalized averaging).
- MOON (Li et al. 2021): ``mu`` = contrastive weight (paper default 1),
  ``temperature`` = softmax temperature of the contrastive term.
"""

FEDAVG: dict = {}
FEDPROX: dict = {"mu": 0.01}
SCAFFOLD: dict = {}
FEDNOVA: dict = {}
MOON: dict = {"mu": 1.0, "temperature": 0.5}

PARAMS = {
    "fedavg": FEDAVG,
    "fedprox": FEDPROX,
    "scaffold": SCAFFOLD,
    "fednova": FEDNOVA,
    "moon": MOON,
}


def for_algorithm(name: str) -> dict:
    """Return a fresh copy of the default parameters for ``name``.

    Returns an empty dict for parameter-free algorithms or unknown names, so the
    caller can always treat the result as the algorithm's parameter set.
    """
    return dict(PARAMS.get(name, {}))
