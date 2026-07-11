"""Server strategy: FedAvg plus global (server-side) evaluation each round.

Extends Flower's ``FedAvg`` with algorithm-specific dispatch in
``aggregate_fit`` (SCAFFOLD control-variate update, FedNova custom aggregation)
and a global evaluation on the shared val/test split after each round, writing
``history.json`` and ``{last,best,round_NNN}.pt`` checkpoints.
"""
import json
from pathlib import Path
from typing import List

import flwr as fl
import numpy as np
import torch
from ultralytics import YOLO

import ultralytics_glue as glue
from weights import set_params


class FederatedStrategy(fl.server.strategy.FedAvg):
    """FedAvg padrão + avaliação global no server após cada rodada.

    Dispatchs algoritmo-específicos no aggregate_fit:
      - scaffold: agrega delta_c e atualiza c_global em disco
      - fednova : usa aggregate customizado (w_new = w_global - coeff * d_total)
                  em vez da média ponderada de pesos
    """

    def __init__(self, eval_yaml: Path, eval_split: str, imgsz: int,
                 base_model: str, results_path: Path,
                 algorithm: str = "fedavg", c_global_path: Path = None,
                 **kwargs):
        super().__init__(**kwargs)
        self.eval_yaml = eval_yaml
        self.eval_split = eval_split
        self.imgsz = imgsz
        self.base_model = base_model
        self.results_path = results_path
        self.algorithm = algorithm
        self.c_global_path = c_global_path
        self.history = []
        # FedNova: snapshot dos pesos globais enviados nesta rodada, capturado
        # em configure_fit. Necessário para a fórmula w_new = w_global - coeff*d.
        self._last_global_arrays: List[np.ndarray] = []
        self._key_order: List[str] = []

    def configure_fit(self, server_round, parameters, client_manager):
        """Snapshot dos pesos globais ANTES de enviar para os clientes.
        Necessário para o aggregate FedNova (que usa w_global - coeff * d_total)."""
        if self.algorithm == "fednova":
            self._last_global_arrays = fl.common.parameters_to_ndarrays(parameters)
            if not self._key_order:
                tmp_model = YOLO(self.base_model)
                self._key_order = list(tmp_model.model.state_dict().keys())
        return super().configure_fit(server_round, parameters, client_manager)

    def _aggregate_fednova(self, results):
        """Agregação FedNova custom (NIID-Bench experiments.py:1098-1127):
            coeff = Σ a_i * n_i / total_n
            d_total[k] = Σ d_i[k] * n_i / total_n
            w_new[k] = w_global[k] - coeff * d_total[k]
        """
        # Lazy import para manter fl_core fora de imports de topo do driver
        from fl_core.algorithms import fednova as core_fednova

        a_list, d_list, n_list = [], [], []
        for _, fit_res in results:
            if not fit_res.metrics:
                continue
            if "a_i" not in fit_res.metrics or "norm_grad" not in fit_res.metrics:
                continue
            a_list.append(float(fit_res.metrics["a_i"]))
            d_list.append(core_fednova.decode_norm_grad_metric(
                fit_res.metrics["norm_grad"]
            ))
            n_list.append(int(fit_res.num_examples))

        if not d_list or not self._last_global_arrays:
            return None

        new_global = core_fednova.aggregate_global_update(
            current_global=self._last_global_arrays,
            key_order=self._key_order,
            a_list=a_list,
            d_list=d_list,
            n_list=n_list,
        )
        return fl.common.ndarrays_to_parameters(new_global)

    def aggregate_fit(self, server_round, results, failures):
        # ---- dispatch FedNova (agregação customizada) ----
        if self.algorithm == "fednova":
            params = self._aggregate_fednova(results)
            if params is None:
                return None, {}
            metrics: dict = {}
        else:
            # ---- agregação padrão FedAvg (média ponderada por num_examples) ----
            params, metrics = super().aggregate_fit(server_round, results, failures)
            if params is None:
                return params, metrics

        # ---- SCAFFOLD: agrega delta_c e atualiza c_global em disco ----
        if self.algorithm == "scaffold" and self.c_global_path:
            glue.server_update_c_global(
                results, self.c_global_path, self.min_available_clients
            )

        arrays = fl.common.parameters_to_ndarrays(params)
        eval_model = YOLO(self.base_model)
        set_params(eval_model, arrays)
        m = eval_model.val(
            data=str(self.eval_yaml),
            split=self.eval_split,
            imgsz=self.imgsz,
            device=0,
            plots=False,
            verbose=False,
        )

        # Per-class breakdown: map50_per_class indexado por nome de classe
        per_class = {}
        try:
            names = eval_model.names  # dict {idx: name}
            ap50 = m.box.ap50  # per-class mAP@0.5
            ap = m.box.maps   # per-class mAP@0.5:0.95
            for i, ci in enumerate(m.box.ap_class_index):
                cname = names.get(int(ci), str(int(ci)))
                per_class[cname] = {
                    "map50": float(ap50[i]) if i < len(ap50) else None,
                    "map5095": float(ap[ci]) if int(ci) < len(ap) else None,
                }
        except Exception as e:
            print(f"  [warn] per-class capture failed: {e}")

        row = {
            "round": server_round,
            "map50": float(m.box.map50),
            "map5095": float(m.box.map),
            "precision": float(m.box.mp),
            "recall": float(m.box.mr),
            "per_class": per_class,
        }
        self.history.append(row)
        print(f"  [round {server_round:>3d}] map50={row['map50']:.4f}  map5095={row['map5095']:.4f}")

        # salva incrementalmente
        self.results_path.write_text(json.dumps(self.history, indent=2))

        # salva checkpoint do round e atualiza last/best.
        # IMPORTANTE: usar torch.save(state_dict) cru para preservar BN.
        # eval_model.save() do Ultralytics funde Conv+BN (inferência otimizada)
        # e perde os parâmetros de BN — bloqueia análise pós-hoc.
        ckpt_dir = self.results_path.parent / "weights"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt = {
            "model_state_dict": eval_model.model.state_dict(),
            "round": server_round,
            "map50": row["map50"],
            "map5095": row["map5095"],
            "algorithm": self.algorithm,
        }
        torch.save(ckpt, ckpt_dir / "last.pt")
        torch.save(ckpt, ckpt_dir / f"round_{server_round:03d}.pt")
        # best.pt: comparar contra rounds ANTERIORES (history sem o row atual).
        # Empate não promove — desempata pelo round mais antigo, padrão de FL.
        prev_best = max((h["map50"] for h in self.history[:-1]), default=-1.0)
        if row["map50"] > prev_best:
            torch.save(ckpt, ckpt_dir / "best.pt")

        return params, metrics
