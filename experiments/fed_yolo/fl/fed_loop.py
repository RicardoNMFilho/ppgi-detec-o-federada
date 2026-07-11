#!/usr/bin/env python3
"""Loop federado direto (sem Flower/Ray): FedAvg/FedProx/SCAFFOLD com YOLOv8.

Equivalente matemático a `fed_avg.py`, sem o overhead de actors/serialização.
Uma única instância YOLO é reutilizada: a cada cliente, troca-se o state_dict
para os pesos globais, treina-se 1 epoch local, extrai-se o state_dict de volta
e descarta-se o checkpoint em disco. A agregação é média ponderada por
n_train_k em numpy.

Hooks de loss (FedProx, SCAFFOLD) são instalados via callback
`on_pretrain_routine_end` do Ultralytics — esse é o momento em que o
trainer já criou seu próprio nn.Module (que substitui o da instância YOLO),
então patchear `trainer.model.loss` chega ao caminho de execução real.

Uso (mesmos args do fed_avg.py):
    python fed_loop.py --exp natural_bysession_K8 --rounds 50 \\
        --local-epochs 1 --batch 64 --eval-on val \\
        --name fedavg_natbs_K8 --seed 0 --algorithm fedavg
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from ultralytics import YOLO

FED = Path(os.environ.get("FED", Path(__file__).resolve().parents[1]))


# ============================================================
# Hooks de loss (FedProx, SCAFFOLD)
# ============================================================

def make_fedprox_hook(w_global: Dict[str, torch.Tensor], mu: float) -> Callable:
    """Retorna um callback Ultralytics que monkeypatch trainer.model.loss
    adicionando o termo proximal (mu/2)||w - w_global||^2."""
    def hook(trainer):
        orig_loss = trainer.model.loss

        def loss_with_prox(batch, preds=None):
            base, items = orig_loss(batch, preds)
            prox = base.new_zeros(())
            for name, p in trainer.model.named_parameters():
                if name in w_global:
                    wg = w_global[name].to(p.device)
                    prox = prox + ((p - wg) ** 2).sum()
            return base + (mu / 2.0) * prox, items

        trainer.model.loss = loss_with_prox
    return hook


def make_scaffold_hook(c_k: Dict[str, torch.Tensor],
                       c_global: Dict[str, torch.Tensor]) -> Callable:
    """Callback que adiciona termo linear <c_global - c_k, w> à loss local."""
    def hook(trainer):
        orig_loss = trainer.model.loss

        def loss_with_scaffold(batch, preds=None):
            base, items = orig_loss(batch, preds)
            corr = base.new_zeros(())
            for name, p in trainer.model.named_parameters():
                if name in c_k and name in c_global:
                    delta = (c_global[name].to(p.device)
                             - c_k[name].to(p.device)).detach()
                    corr = corr + (delta * p).sum()
            return base + corr, items

        trainer.model.loss = loss_with_scaffold
    return hook


# ============================================================
# Cliente: um dicionário, sem classe
# ============================================================

def load_clients(exp_dir: Path) -> List[Dict]:
    clients = []
    for cdir in sorted(exp_dir.glob("client_*")):
        cid = int(cdir.name.split("_")[1])
        data_yaml = cdir / "data.yaml"
        n_train = sum(1 for ln in (cdir / "train.txt").open() if ln.strip())
        clients.append({"cid": cid, "data_yaml": data_yaml, "n_train": n_train})
    return clients


# ============================================================
# Loop principal
# ============================================================

def state_to_numpy(state: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy() for k, v in state.items()}


def aggregate_fedavg(client_states: List[Dict[str, np.ndarray]],
                     client_sizes: List[int]) -> Dict[str, np.ndarray]:
    """Média ponderada por n_train. Acumulado em float64 p/ estabilidade."""
    total = sum(client_sizes)
    weights = [s / total for s in client_sizes]
    keys = client_states[0].keys()
    agg = {}
    for k in keys:
        ref = client_states[0][k]
        if ref.dtype.kind in "iu":  # ints (não fazer média de buffers int)
            agg[k] = client_states[0][k].copy()
        else:
            acc = np.zeros_like(ref, dtype=np.float64)
            for w, cs in zip(weights, client_states):
                acc += w * cs[k].astype(np.float64)
            agg[k] = acc.astype(ref.dtype)
    return agg


def install_global_weights(model: YOLO, global_np: Dict[str, np.ndarray]) -> None:
    """Carrega global_np (dict de numpy) em model.model.state_dict()."""
    sd = model.model.state_dict()
    new_sd = {}
    for k in sd:
        v = global_np[k]
        new_sd[k] = torch.from_numpy(v).to(sd[k].device).to(sd[k].dtype)
    model.model.load_state_dict(new_sd, strict=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="nome em fl/partitions/<exp>/")
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--local-epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--base-model",
                    default=str(FED / "yolov8n_auair_init.pt"))
    ap.add_argument("--eval-on", choices=["val", "test"], default="val")
    ap.add_argument("--name", required=True, help="nome do run p/ logs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--algorithm", choices=["fedavg", "fedprox", "scaffold"],
                    default="fedavg")
    ap.add_argument("--mu", type=float, default=0.01)
    ap.add_argument("--scaffold-lr", type=float, default=0.01)
    args = ap.parse_args()

    exp_dir = FED / "fl/partitions" / args.exp
    assert exp_dir.exists(), f"partição não existe: {exp_dir}"
    clients = load_clients(exp_dir)
    n_clients = len(clients)
    print(f"=== {n_clients} clientes em {exp_dir}", flush=True)

    eval_yaml = clients[0]["data_yaml"]  # val/test compartilhado
    results_dir = FED / "runs" / "fl_runs" / args.name
    results_dir.mkdir(parents=True, exist_ok=True)
    history_path = results_dir / "history.json"
    config_dump = {
        "exp": args.exp, "rounds": args.rounds, "local_epochs": args.local_epochs,
        "batch": args.batch, "imgsz": args.imgsz, "base_model": args.base_model,
        "eval_on": args.eval_on, "seed": args.seed, "n_clients": n_clients,
        "algorithm": args.algorithm, "mu": args.mu, "scaffold_lr": args.scaffold_lr,
        "backend": "fed_loop.py (no flower)",
    }
    (results_dir / "config.json").write_text(json.dumps(config_dump, indent=2))

    # Estado em memória
    torch.manual_seed(args.seed)
    model = YOLO(args.base_model)
    # global_state como numpy CPU, p/ aggregate eficiente
    global_state = state_to_numpy(model.model.state_dict())

    # SCAFFOLD: c_global (servidor) e c_k (por cliente)
    c_global = None
    c_k_all = None
    if args.algorithm == "scaffold":
        # zeros do tamanho de cada parâmetro (apenas params, não buffers)
        c_global = {n: torch.zeros_like(p, device="cpu")
                    for n, p in model.model.named_parameters()}
        c_k_all = {c["cid"]: {n: torch.zeros_like(p, device="cpu")
                              for n, p in model.model.named_parameters()}
                   for c in clients}

    work_root = FED / "runs" / "fl_work_loop"
    work_root.mkdir(parents=True, exist_ok=True)

    history = []
    t_global = time.time()
    for r in range(1, args.rounds + 1):
        t_round = time.time()
        client_states_np: List[Dict[str, np.ndarray]] = []
        client_sizes: List[int] = []
        deltas: List[Dict[str, torch.Tensor]] = []  # SCAFFOLD

        for c in clients:
            cid = c["cid"]
            # Restaura pesos globais
            install_global_weights(model, global_state)
            # Snapshot w_t (referência para FedProx + SCAFFOLD update)
            w_t_cpu = {n: p.detach().clone().cpu()
                       for n, p in model.model.named_parameters()}

            # Instala callback de loss adequado
            hook = None
            if args.algorithm == "fedprox":
                hook = make_fedprox_hook(w_t_cpu, args.mu)
            elif args.algorithm == "scaffold":
                hook = make_scaffold_hook(c_k_all[cid], c_global)
            if hook is not None:
                model.add_callback("on_pretrain_routine_end", hook)

            run_name = f"client_{cid}_round_{r}"
            try:
                model.train(
                    data=str(c["data_yaml"]),
                    epochs=args.local_epochs,
                    imgsz=args.imgsz,
                    batch=args.batch,
                    device=0,
                    seed=args.seed + 1000 * r,
                    project=str(work_root),
                    name=run_name,
                    exist_ok=True,
                    plots=False,
                    verbose=False,
                    save=False,
                    val=False,
                )
            finally:
                if hook is not None:
                    # remove callback p/ não acumular
                    cb_list = model.callbacks.get("on_pretrain_routine_end", [])
                    if hook in cb_list:
                        cb_list.remove(hook)
                # Ultralytics apaga overrides["model"] em _reset_ckpt_args após
                # train() — restaura para que a próxima chamada não estoure
                # KeyError: 'model' em engine/model.py:766.
                model.overrides["model"] = args.base_model
                # limpa diretório de treino p/ não estourar disco
                shutil.rmtree(work_root / run_name, ignore_errors=True)

            # Captura pesos pós-treino (state_dict cobre params + buffers BN)
            trained = state_to_numpy(model.model.state_dict())
            client_states_np.append(trained)
            client_sizes.append(c["n_train"])

            # SCAFFOLD: atualiza c_k (Option II Karimireddy 2020)
            if args.algorithm == "scaffold":
                K = args.local_epochs * max(1, c["n_train"] // args.batch)
                eta = args.scaffold_lr
                ck_old = c_k_all[cid]
                ck_new = {}
                delta = {}
                for n, p in model.model.named_parameters():
                    p_cpu = p.detach().cpu()
                    update = (w_t_cpu[n] - p_cpu) / (K * eta)
                    ck_new[n] = ck_old[n] - c_global[n] + update
                    delta[n] = ck_new[n] - ck_old[n]
                c_k_all[cid] = ck_new
                deltas.append(delta)

        # Agrega pesos (FedAvg/FedProx/SCAFFOLD usam mesma agregação)
        global_state = aggregate_fedavg(client_states_np, client_sizes)

        # SCAFFOLD: agrega c_global a partir dos deltas
        if args.algorithm == "scaffold" and deltas:
            S = len(deltas)
            N = n_clients
            for n in c_global:
                avg_dc = torch.stack([d[n] for d in deltas]).mean(dim=0)
                c_global[n] = c_global[n] + (S / N) * avg_dc

        # Avalia global no val/test compartilhado
        install_global_weights(model, global_state)
        m = model.val(
            data=str(eval_yaml),
            split=args.eval_on,
            imgsz=args.imgsz,
            device=0,
            plots=False,
            verbose=False,
        )
        row = {
            "round": r,
            "map50": float(m.box.map50),
            "map5095": float(m.box.map),
            "precision": float(m.box.mp),
            "recall": float(m.box.mr),
            "round_time_s": time.time() - t_round,
        }
        history.append(row)
        history_path.write_text(json.dumps(history, indent=2))
        print(f"  [round {r:>3d}/{args.rounds}] map50={row['map50']:.4f}  "
              f"map5095={row['map5095']:.4f}  ({row['round_time_s']:.1f}s)",
              flush=True)

    print(f"\n=== concluído em {(time.time()-t_global)/60:.1f} min ===")
    print(f"  resultados: {results_dir}")
    if history:
        last = history[-1]
        print(f"  final: map50={last['map50']:.4f}  map5095={last['map5095']:.4f}")


if __name__ == "__main__":
    main()
