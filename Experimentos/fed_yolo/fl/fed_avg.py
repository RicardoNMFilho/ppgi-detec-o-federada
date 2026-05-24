#!/usr/bin/env python3
"""Simulação Flower: FedAvg + YOLOv8n + AU-AIR (clientes sequenciais via GPU única).

Cada cliente é configurado por sua pasta em fl/partitions/<exp>/client_<k>/.
Avaliação global (server-side) usa o val/test definidos no data.yaml de qualquer
cliente (são os mesmos para todos).

Uso:
    python fed_avg.py \\
        --exp altitude_K5 \\
        --rounds 50 --local-epochs 1 --batch 16 \\
        --base-model yolov8n.pt \\
        --eval-on test \\
        --name fedavg_altitude_K5_s0 \\
        --seed 0
"""
import argparse
import json
import shutil
from collections import OrderedDict
from pathlib import Path
from typing import List, Tuple

import flwr as fl
import numpy as np
import torch
from flwr.common import Context, NDArrays, Scalar
from ultralytics import YOLO

FED = Path("/home/ricardo/Documents/ppgi/Experimentos/fed_yolo")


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
                 scaffold_lr: float = 0.01):
        self.cid = cid
        self.data_yaml = data_yaml
        self.work_dir = work_dir
        self.base_model = base_model
        self.local_epochs = local_epochs
        self.batch = batch
        self.imgsz = imgsz
        self.seed = seed
        self.algorithm = algorithm
        self.mu = mu
        self.scaffold_lr = scaffold_lr
        self.model = YOLO(base_model)
        self.n_train = sum(1 for _ in (data_yaml.parent / "train.txt").open())

    def get_parameters(self, config):
        return get_params(self.model)

    def _install_scaffold_hook(self, c_k: dict, c_global: dict):
        """SCAFFOLD: termo linear <(-c_k + c), w> na loss local (grad: -c_k + c).
        Move c_k/c_global pro device de p a cada chamada (modelo pode estar em CPU
        antes do train e em CUDA durante)."""
        original_loss = self.model.model.loss

        def loss_with_scaffold(batch, preds=None):
            base, items = original_loss(batch, preds)
            corr = base.new_zeros(())
            for name, p in self.model.model.named_parameters():
                if name in c_k and name in c_global:
                    delta = (c_global[name].to(p.device) - c_k[name].to(p.device)).detach()
                    corr = corr + (delta * p).sum()
            return base + corr, items

        self.model.model.loss = loss_with_scaffold
        return original_loss

    def _install_fedprox_hook(self, mu: float):
        """Monkey-patch model.loss para somar termo proximal (mu/2)||w-w_t||^2.
        w_t é capturado neste momento (após set_params) como cópia detached.
        Retorna a função original p/ desfazer."""
        # snapshot dos parâmetros globais (w_t) no device do modelo
        w_global = {}
        for name, p in self.model.model.named_parameters():
            w_global[name] = p.detach().clone()

        original_loss = self.model.model.loss

        def loss_with_prox(batch, preds=None):
            base, items = original_loss(batch, preds)
            prox = base.new_zeros(())
            for name, p in self.model.model.named_parameters():
                if name in w_global:
                    prox = prox + ((p - w_global[name]) ** 2).sum()
            return base + (mu / 2.0) * prox, items

        self.model.model.loss = loss_with_prox
        return original_loss

    def fit(self, parameters: NDArrays, config) -> Tuple[NDArrays, int, dict]:
        set_params(self.model, parameters)

        # snapshot do modelo global ANTES do treino (w_t)
        w_global = {n: p.detach().clone() for n, p in self.model.model.named_parameters()}

        original_loss = None
        # carregamento de variáveis de controle para SCAFFOLD
        c_k_path = self.work_dir / f"c_k_{self.cid}.pt"
        c_global_path = self.work_dir.parent / "c_global.pt"
        c_k = None
        c_global = None

        if self.algorithm == "fedprox":
            original_loss = self._install_fedprox_hook(self.mu)
        elif self.algorithm == "scaffold":
            # carrega em CPU; o hook e a atualização movem para o device de p
            if c_k_path.exists():
                c_k = torch.load(c_k_path, map_location="cpu")
            else:
                c_k = {n: torch.zeros_like(p, device="cpu") for n, p in self.model.model.named_parameters()}
            if c_global_path.exists():
                c_global = torch.load(c_global_path, map_location="cpu")
            else:
                c_global = {n: torch.zeros_like(p, device="cpu") for n, p in self.model.model.named_parameters()}
            original_loss = self._install_scaffold_hook(c_k, c_global)

        rnd = config.get("server_round", 0)
        run_name = f"client_{self.cid}_round_{rnd}"
        try:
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
            )
        finally:
            if original_loss is not None:
                self.model.model.loss = original_loss

        # SCAFFOLD: atualizar c_k usando Option II (Karimireddy 2020):
        # c_k_new = c_k - c_global + (w_t - w_local) / (K * eta)
        # onde K = epochs * num_batches, eta = lr efetivo
        if self.algorithm == "scaffold" and c_k is not None and c_global is not None:
            K = self.local_epochs * max(1, self.n_train // self.batch)
            eta = self.scaffold_lr
            c_k_new = {}
            for name, p in self.model.model.named_parameters():
                dev = p.device
                if name in c_k:
                    wg = w_global[name].to(dev)
                    ck = c_k[name].to(dev)
                    cg = c_global[name].to(dev)
                    update = (wg - p.detach()) / (K * eta)
                    c_k_new[name] = ck - cg + update
                else:
                    c_k_new[name] = torch.zeros_like(p)
            # salva em CPU para portabilidade entre runs
            torch.save({n: v.cpu() for n, v in c_k_new.items()}, c_k_path)
            # delta_c_k = c_k_new - c_k_old (numpy CPU)
            delta_c = {n: (c_k_new[n].cpu() - c_k[n].cpu()).numpy() for n in c_k_new}
            import pickle
            metrics = {"delta_c": pickle.dumps(delta_c)}
        else:
            metrics = {}

        # apaga artefatos para não consumir disco
        run_path = self.work_dir / run_name
        if run_path.exists():
            shutil.rmtree(run_path, ignore_errors=True)
        return get_params(self.model), self.n_train, metrics

    def evaluate(self, parameters: NDArrays, config) -> Tuple[float, int, dict]:
        # avaliação local (não usada na estratégia, server avalia global)
        return 0.0, self.n_train, {}


def make_client_fn(exp_dir: Path, base_model: str, local_epochs: int,
                   batch: int, imgsz: int, seed: int,
                   algorithm: str = "fedavg", mu: float = 0.01,
                   scaffold_lr: float = 0.01):
    def client_fn(context: Context) -> fl.client.Client:
        cid = context.node_config["partition-id"]
        data_yaml = exp_dir / f"client_{cid}" / "data.yaml"
        work_dir = FED / "runs" / "fl_work" / f"client_{cid}"
        work_dir.mkdir(parents=True, exist_ok=True)
        return YoloClient(
            str(cid), data_yaml, work_dir, base_model,
            local_epochs, batch, imgsz, seed,
            algorithm=algorithm, mu=mu, scaffold_lr=scaffold_lr,
        ).to_client()
    return client_fn


# ============================================================
# Estratégia FedAvg com avaliação global (server-side)
# ============================================================

class FedAvgWithServerEval(fl.server.strategy.FedAvg):
    """FedAvg padrão + avaliação global no server após cada rodada.
    Se algorithm=scaffold, agrega também as variáveis de controle delta_c."""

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

    def aggregate_fit(self, server_round, results, failures):
        params, metrics = super().aggregate_fit(server_round, results, failures)
        if params is None:
            return params, metrics

        # SCAFFOLD: agrega delta_c de cada cliente e atualiza c_global (em CPU)
        if self.algorithm == "scaffold" and self.c_global_path:
            import pickle
            import numpy as np
            deltas = []
            for _, fit_res in results:
                if fit_res.metrics and "delta_c" in fit_res.metrics:
                    deltas.append(pickle.loads(fit_res.metrics["delta_c"]))
            if deltas:
                S = len(deltas)
                N = self.min_available_clients
                if self.c_global_path.exists():
                    c_global = torch.load(self.c_global_path, map_location="cpu")
                else:
                    c_global = {k: torch.zeros_like(torch.from_numpy(v))
                               for k, v in deltas[0].items()}
                # c_global += (S/N) * mean(delta_c)
                for k in c_global:
                    avg_dc = np.mean([d[k] for d in deltas if k in d], axis=0)
                    c_global[k] = c_global[k] + (S / N) * torch.from_numpy(avg_dc)
                torch.save(c_global, self.c_global_path)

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
        row = {
            "round": server_round,
            "map50": float(m.box.map50),
            "map5095": float(m.box.map),
            "precision": float(m.box.mp),
            "recall": float(m.box.mr),
        }
        self.history.append(row)
        print(f"  [round {server_round:>3d}] map50={row['map50']:.4f}  map5095={row['map5095']:.4f}")
        # salva incrementalmente
        self.results_path.write_text(json.dumps(self.history, indent=2))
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
    ap.add_argument("--algorithm", choices=["fedavg", "fedprox", "scaffold"],
                    default="fedavg")
    ap.add_argument("--mu", type=float, default=0.01,
                    help="coef proximal do FedProx (Li 2020 sugere {0.001,0.01,0.1,1})")
    ap.add_argument("--scaffold-lr", type=float, default=0.01,
                    help="lr usado pelo SCAFFOLD para a atualização de c_k")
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
    }
    (results_dir / "config.json").write_text(json.dumps(config_dump, indent=2))

    # c_global compartilhado entre clientes e server. Path fixo p/ clientes lerem.
    c_global_path = FED / "runs" / "fl_work" / "c_global.pt"
    c_global_path.parent.mkdir(parents=True, exist_ok=True)
    # limpa estado anterior (cada execução começa do zero)
    if c_global_path.exists():
        c_global_path.unlink()
    # também limpa c_k por cliente
    for ck in (FED / "runs" / "fl_work").glob("client_*/c_k_*.pt"):
        ck.unlink()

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
        algorithm=args.algorithm, mu=args.mu, scaffold_lr=args.scaffold_lr,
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
