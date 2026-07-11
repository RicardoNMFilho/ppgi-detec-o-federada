#!/usr/bin/env python3
"""Simulação Flower: FL + YOLOv8n + AU-AIR (clientes sequenciais via GPU única).

Algoritmos suportados (via --algorithm), todos portados/auditados contra
NIID-Bench (Li et al. 2022, https://github.com/Xtra-Computing/NIID-Bench):

  - fedavg  : média ponderada padrão (McMahan 2017).
  - fedprox : termo proximal (mu/2)||w - w_t||^2 na loss (Li 2020).
  - scaffold: variáveis de controle c_k, c_global; correção post-step
              -c_k + c no grad (Karimireddy 2020).
  - fednova : normaliza atualizações locais por a_i (effective steps com
              momentum); servidor agrega como w_new = w_global - coeff*d_total
              em vez de média de pesos (Wang 2020).

Cada cliente é configurado por sua pasta em fl/partitions/<exp>/client_<k>/.
Avaliação global (server-side) usa o val/test definidos no data.yaml de qualquer
cliente (são os mesmos para todos).

Uso:
    python fed_avg.py \\
        --exp natural_bysession_K8 \\
        --rounds 10 --local-epochs 15 --batch 64 \\
        --base-model yolov8n_auair_init.pt \\
        --eval-on val \\
        --name fednova_natbs_K8 \\
        --algorithm fednova \\
        --seed 0
"""
import argparse
import json
import os
import shutil
import sys
from collections import OrderedDict
from pathlib import Path
from typing import List, Tuple

import flwr as fl
import numpy as np
import torch
from flwr.common import Context, NDArrays, Scalar
from ultralytics import YOLO

FED = Path(os.environ.get("FED", Path(__file__).resolve().parents[1]))

# Cola Ultralytics ↔ fl_core: integração entre os algoritmos puros de
# `fl_core.algorithms.*` (independentes de modelo/framework) e o trainer YOLO.
# Para usar outro detector: criar `<projeto>/fl/<framework>_glue.py` análogo
# reusando fl_core sem alteração.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ultralytics_glue as glue  # noqa: E402

# Lista de algoritmos suportados (em sincronia com fl_core.algorithms.SUPPORTED)
SUPPORTED_ALGORITHMS = ["fedavg", "fedprox", "scaffold", "fednova", "moon"]


# ============================================================
# Helpers de (de)serialização de pesos do modelo
# ============================================================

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


# ============================================================
# Cliente Flower
# ============================================================

class YoloClient(fl.client.NumPyClient):
    def __init__(self, cid: str, data_yaml: Path, work_dir: Path,
                 base_model: str, local_epochs: int, batch: int, imgsz: int,
                 seed: int, algorithm: str = "fedavg", mu: float = 0.01,
                 moon_temperature: float = 0.5,
                 optimizer: str = "auto",
                 lr0: float = 0.01, close_mosaic: int = 10):
        self.cid = cid
        self.data_yaml = data_yaml
        self.work_dir = work_dir
        self.base_model = base_model
        self.local_epochs = local_epochs
        self.batch = batch
        self.imgsz = imgsz
        self.seed = seed
        self.algorithm = algorithm
        self.moon_temperature = moon_temperature
        self.mu = mu
        self.optimizer = optimizer
        self.lr0 = lr0
        self.close_mosaic = close_mosaic
        # SCAFFOLD e FedNova lêem lr/momentum corrente do optimizer Ultralytics
        # via callback on_train_batch_end (em ultralytics_glue.py) — não há
        # hiperparâmetro próprio aqui. Robusto a mudanças no trainer.
        self.model = YOLO(base_model)
        # Lê o caminho de train.txt do próprio data.yaml (pós-reorg train.txt vive
        # em experiments/data/auair/partitions/, fora de fl/partitions/).
        import yaml as _yaml
        with data_yaml.open() as _f:
            _dy = _yaml.safe_load(_f)
        _train_path = Path(_dy["train"])
        self.n_train = sum(1 for _ in _train_path.open())

    def get_parameters(self, config):
        return get_params(self.model)

    def fit(self, parameters: NDArrays, config) -> Tuple[NDArrays, int, dict]:
        """Loop de fit do cliente.

        Cada algoritmo (fedavg, fedprox, scaffold, fednova) dispatcha para
        `ultralytics_glue.*` que por sua vez delega a matemática para
        `fl_core.algorithms.*`. Estrutura:

          1. set_params: aplica pesos globais recebidos do servidor
          2. captura snapshot w_global (state_dict completo)
          3. (algoritmo-específico) instala hooks de loss/callback
          4. model.train() (Ultralytics)
          5. (algoritmo-específico) cleanup do hook/callback no finally
          6. (algoritmo-específico) finaliza estado e métricas
          7. retorna params atualizados + métricas para o servidor
        """
        set_params(self.model, parameters)

        # ---- snapshot w_global (passo 2) ----
        # state_dict completo (params + BN float buffers) — usado por SCAFFOLD
        # e FedNova para calcular as quantidades pós-treino.
        w_global_state = {
            k: v.detach().clone()
            for k, v in self.model.model.state_dict().items()
        }

        # ---- instalação de hook/callback (passo 3) ----
        original_loss = None
        scaffold_cb = None
        scaffold_counter = None
        c_k = None
        c_global = None
        fednova_cb = None
        fednova_counter = None
        moon_handles = None

        if self.algorithm == "fedprox":
            original_loss = glue.install_fedprox_hook(self.model, self.mu)
        elif self.algorithm == "scaffold":
            scaffold_counter, scaffold_cb, c_k, c_global = glue.setup_scaffold(
                self.model, self.work_dir, self.cid
            )
        elif self.algorithm == "fednova":
            fednova_counter, fednova_cb = glue.setup_fednova(self.model)
        elif self.algorithm == "moon":
            original_loss, _moon_bucket, moon_handles = glue.setup_moon(
                self.model, self.work_dir, self.cid,
                mu=self.mu, temperature=self.moon_temperature,
            )

        rnd = config.get("server_round", 0)
        run_name = f"client_{self.cid}_round_{rnd}"
        try:
            # ---- treino local (passo 4) ----
            self.model.train(
                data=str(self.data_yaml),
                epochs=self.local_epochs,
                imgsz=self.imgsz,
                batch=self.batch,
                device=0,
                seed=self.seed + 1000 * int(rnd),
                project=str(self.work_dir),
                name=run_name,
                exist_ok=True,
                plots=False,
                verbose=False,
                save=False,
                val=False,
                optimizer=self.optimizer,
                lr0=self.lr0,
                close_mosaic=self.close_mosaic,
            )
        finally:
            # ---- cleanup dos hooks (passo 5) ----
            if self.algorithm == "moon" and moon_handles is not None:
                # teardown_moon restaura loss original + remove hooks
                glue.teardown_moon(self.model, original_loss, moon_handles)
            elif original_loss is not None:
                # FedProx: só restaura loss
                self.model.model.loss = original_loss
            if scaffold_cb is not None:
                glue.teardown_scaffold(self.model, scaffold_cb)
            if fednova_cb is not None:
                glue.teardown_fednova(self.model, fednova_cb)

        # ---- finalização do estado e métricas (passo 6) ----
        metrics: dict = {}
        if self.algorithm == "scaffold":
            delta_c_blob = glue.finalize_scaffold(
                self.model, self.work_dir, self.cid,
                c_k, c_global, w_global_state,
                scaffold_counter["sum_lr"],
            )
            metrics = {"delta_c": delta_c_blob}
        elif self.algorithm == "fednova":
            a_i, norm_grad_blob = glue.finalize_fednova(
                self.model, w_global_state, fednova_counter,
            )
            metrics = {"a_i": float(a_i), "norm_grad": norm_grad_blob}
        elif self.algorithm == "moon":
            # Salva o modelo deste cliente como prev_net para o próximo round
            glue.finalize_moon(self.model, self.work_dir, self.cid)

        # apaga artefatos transientes do Ultralytics para não consumir disco
        run_path = self.work_dir / run_name
        if run_path.exists():
            shutil.rmtree(run_path, ignore_errors=True)
        # ---- retorno (passo 8) ----
        return get_params(self.model), self.n_train, metrics

    def evaluate(self, parameters: NDArrays, config) -> Tuple[float, int, dict]:
        # avaliação local (não usada na estratégia, server avalia global)
        return 0.0, self.n_train, {}


def make_client_fn(exp_dir: Path, base_model: str, local_epochs: int,
                   batch: int, imgsz: int, seed: int,
                   algorithm: str = "fedavg", mu: float = 0.01,
                   moon_temperature: float = 0.5,
                   optimizer: str = "auto",
                   lr0: float = 0.01, close_mosaic: int = 10):
    def client_fn(context: Context) -> fl.client.Client:
        cid = context.node_config["partition-id"]
        data_yaml = exp_dir / f"client_{cid}" / "data.yaml"
        work_dir = FED / "runs" / "fl_work" / f"client_{cid}"
        work_dir.mkdir(parents=True, exist_ok=True)
        return YoloClient(
            str(cid), data_yaml, work_dir, base_model,
            local_epochs, batch, imgsz, seed,
            algorithm=algorithm, mu=mu,
            moon_temperature=moon_temperature,
            optimizer=optimizer, lr0=lr0, close_mosaic=close_mosaic,
        ).to_client()
    return client_fn


# ============================================================
# Estratégia FedAvg com avaliação global (server-side)
# ============================================================

class FedAvgWithServerEval(fl.server.strategy.FedAvg):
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


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="nome em fl/partitions/<exp>/")
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--base-model",
                    default=str(FED / "yolov8n_auair_init.pt"),
                    help="Checkpoint inicial com head já adaptado ao dataset")
    ap.add_argument("--eval-on", choices=["val", "test"], default="test")
    ap.add_argument("--name", required=True, help="nome do experimento p/ logs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--algorithm",
                    choices=SUPPORTED_ALGORITHMS,
                    default="fedavg")
    ap.add_argument("--mu", type=float, default=0.01,
                    help="FedProx: coef proximal (Li 2020 sugere {0.001,0.01,0.1,1}); "
                         "MOON: peso do termo contrastivo (Li 2021 sugere {1, 5, 10})")
    ap.add_argument("--moon-temperature", type=float, default=0.5,
                    help="MOON: temperatura T do softmax do termo contrastivo (default 0.5)")
    ap.add_argument("--optimizer", default="auto",
                    choices=["auto", "SGD", "Adam", "AdamW"],
                    help="otimizador local Ultralytics (FedPylot usa SGD)")
    ap.add_argument("--lr0", type=float, default=0.01,
                    help="learning rate inicial (FedPylot: 0.01 com SGD)")
    ap.add_argument("--close-mosaic", type=int, default=10,
                    help="desliga mosaic nas últimas N epochs (Ultralytics default=10; "
                         "para E pequeno use 0 para manter mosaic ativo)")
    args = ap.parse_args()

    exp_dir = FED / "fl/partitions" / args.exp
    assert exp_dir.exists(), f"partição não existe: {exp_dir}"
    clients_dirs = sorted(exp_dir.glob("client_*"))
    n_clients = len(clients_dirs)
    print(f"=== {n_clients} clientes em {exp_dir}")

    # qualquer cliente serve para dar o data.yaml com val/test compartilhado
    eval_yaml = clients_dirs[0] / "data.yaml"
    results_dir = FED / "runs" / "fl_runs" / args.name
    results_dir.mkdir(parents=True, exist_ok=True)
    results_path = results_dir / "history.json"
    config_dump = {
        "exp": args.exp, "rounds": args.rounds, "local_epochs": args.local_epochs,
        "batch": args.batch, "imgsz": args.imgsz, "base_model": args.base_model,
        "eval_on": args.eval_on, "seed": args.seed, "n_clients": n_clients,
        "algorithm": args.algorithm, "mu": args.mu,
        "moon_temperature": args.moon_temperature,
        "optimizer": args.optimizer, "lr0": args.lr0,
        "close_mosaic": args.close_mosaic,
    }
    (results_dir / "config.json").write_text(json.dumps(config_dump, indent=2))

    # c_global compartilhado entre clientes e server. Path fixo p/ clientes lerem.
    c_global_path = FED / "runs" / "fl_work" / "c_global.pt"
    c_global_path.parent.mkdir(parents=True, exist_ok=True)
    # limpa estado anterior (cada execução começa do zero)
    if c_global_path.exists():
        c_global_path.unlink()
    # também limpa c_k por cliente (SCAFFOLD)
    for ck in (FED / "runs" / "fl_work").glob("client_*/c_k_*.pt"):
        ck.unlink()
    # e prev_net por cliente (MOON), pra começar do zero
    for mp in (FED / "runs" / "fl_work").glob("client_*/moon_prev_*.pt"):
        mp.unlink()

    strategy = FedAvgWithServerEval(
        eval_yaml=eval_yaml, eval_split=args.eval_on, imgsz=args.imgsz,
        base_model=args.base_model, results_path=results_path,
        algorithm=args.algorithm, c_global_path=c_global_path,
        fraction_fit=1.0, fraction_evaluate=0.0,
        min_fit_clients=n_clients, min_available_clients=n_clients,
        on_fit_config_fn=lambda r: {"server_round": r},
    )

    client_fn = make_client_fn(
        exp_dir, args.base_model, args.local_epochs, args.batch, args.imgsz, args.seed,
        optimizer=args.optimizer, lr0=args.lr0, close_mosaic=args.close_mosaic,
        algorithm=args.algorithm, mu=args.mu,
        moon_temperature=args.moon_temperature,
    )
    client_app = fl.client.ClientApp(client_fn=client_fn)

    def server_fn(context: Context):
        return fl.server.ServerAppComponents(
            strategy=strategy,
            config=fl.server.ServerConfig(num_rounds=args.rounds),
        )

    server_app = fl.server.ServerApp(server_fn=server_fn)

    # Roda em ray-free simulation, sequencial (1 GPU)
    fl.simulation.run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=n_clients,
        backend_config={
            "client_resources": {"num_cpus": 1, "num_gpus": 1},  # 1 GPU compartilhada
            "init_args": {"num_cpus": 4, "num_gpus": 1, "include_dashboard": False},
        },
    )

    print(f"\n=== resultados em {results_dir} ===")
    if strategy.history:
        last = strategy.history[-1]
        print(f"  final round {last['round']}: map50={last['map50']:.4f}  map5095={last['map5095']:.4f}")


if __name__ == "__main__":
    main()
