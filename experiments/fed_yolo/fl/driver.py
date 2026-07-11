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
  - moon    : termo contrastivo model-level entre repr. atual/global/prev
              (Li 2021).

Este arquivo é só o entry point: resolve os argumentos e conecta as peças. A
implementação vive em módulos dedicados no mesmo diretório:
  - weights.py  : (de)serialização state_dict <-> NDArrays
  - client.py   : YoloClient + make_client_fn (treino local por algoritmo)
  - strategy.py : FederatedStrategy (agregação + avaliação global + checkpoints)

Cada cliente é configurado por sua pasta em fl/partitions/<exp>/client_<k>/.
Avaliação global (server-side) usa o val/test definidos no data.yaml de qualquer
cliente (são os mesmos para todos).

Uso:
    python driver.py \\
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

import flwr as fl
from flwr.common import Context

from _env import FED
from fl_core.algorithms import params as algo_params_mod
from client import make_client_fn
from strategy import FederatedStrategy

# Lista de algoritmos suportados (em sincronia com fl_core.algorithms.SUPPORTED)
SUPPORTED_ALGORITHMS = ["fedavg", "fedprox", "scaffold", "fednova", "moon"]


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
    # Overrides opcionais por algoritmo. O default de cada um vem do arquivo
    # de constantes fl_core/algorithms/params.py — nada é compartilhado entre
    # algoritmos (o mu do FedProx e o mu do MOON são flags distintas).
    ap.add_argument("--fedprox-mu", type=float, default=None,
                    help="FedProx: coef proximal (default: params.FEDPROX['mu'])")
    ap.add_argument("--moon-mu", type=float, default=None,
                    help="MOON: peso do termo contrastivo (default: params.MOON['mu'])")
    ap.add_argument("--moon-temperature", type=float, default=None,
                    help="MOON: temperatura T (default: params.MOON['temperature'])")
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
    # Parâmetros do algoritmo: defaults do arquivo de constantes + overrides CLI.
    algo_params = algo_params_mod.for_algorithm(args.algorithm)
    if args.algorithm == "fedprox" and args.fedprox_mu is not None:
        algo_params["mu"] = args.fedprox_mu
    if args.algorithm == "moon":
        if args.moon_mu is not None:
            algo_params["mu"] = args.moon_mu
        if args.moon_temperature is not None:
            algo_params["temperature"] = args.moon_temperature

    config_dump = {
        "exp": args.exp, "rounds": args.rounds, "local_epochs": args.local_epochs,
        "batch": args.batch, "imgsz": args.imgsz, "base_model": args.base_model,
        "eval_on": args.eval_on, "seed": args.seed, "n_clients": n_clients,
        "algorithm": args.algorithm, "algo_params": algo_params,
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

    strategy = FederatedStrategy(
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
        algorithm=args.algorithm, algo_params=algo_params,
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
