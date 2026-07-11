"""Cola Ultralytics ↔ fl_core.

Este módulo conecta os algoritmos puros de `fl_core.algorithms.*` ao
trainer Ultralytics do YOLOv8. Responsabilidades:

  - FedProx: monkey-patch de `model.model.loss`
  - SCAFFOLD: callback `on_train_batch_end` para correção pós optimizer.step()
  - FedNova: callback `on_train_batch_end` para contar `tau`, mais cálculo
    final de a_i e norm_grad
  - MOON: 3 modelos vivos (current/global frozen/prev frozen) + forward hooks
    em SPPF + monkey-patch de loss adicionando termo contrastivo InfoNCE

Para usar outro detector (Faster R-CNN da torchvision, RT-DETR, etc.):
  - Criar um glue análogo em `<projeto>/fl/<framework>_glue.py`
  - Reusar `fl_core.algorithms.*` sem alteração
"""
import copy
import sys
from pathlib import Path
from typing import Callable, Dict, Tuple

import torch
from ultralytics import YOLO

# Adiciona experiments/ ao sys.path para importar fl_core
_EXPERIMENTOS = Path(__file__).resolve().parents[2]
if str(_EXPERIMENTOS) not in sys.path:
    sys.path.insert(0, str(_EXPERIMENTOS))

from fl_core.algorithms import fedprox, scaffold, fednova, moon  # noqa: E402

# YOLOv8 backbone termina no índice 9 (SPPF) — a representação z é o output
# dessa camada (B, C, H, W), com C dependente do width_multiple (256 no
# YOLOv8n). Pool global converte para vetor (B, C).
_SPPF_LAYER_INDEX = 9


# ============================================================
# FedProx — monkey-patch de model.model.loss
# ============================================================

def install_fedprox_hook(yolo: YOLO, mu: float) -> Callable:
    """Monkey-patch de `yolo.model.loss` para somar o termo proximal a cada
    forward. O cálculo do termo delega para `fl_core.algorithms.fedprox`.

    Args:
        yolo: instância YOLO já com pesos globais carregados (após set_params).
        mu: coeficiente proximal.

    Returns:
        Função de loss original, para restauração via finally:
            yolo.model.loss = original_loss
    """
    w_global = fedprox.capture_global_snapshot(yolo.model)
    original_loss = yolo.model.loss

    def loss_with_prox(batch, preds=None):
        base, items = original_loss(batch, preds)
        prox = fedprox.compute_proximal_term(yolo.model, w_global, mu)
        return base + prox, items

    yolo.model.loss = loss_with_prox
    return original_loss


# ============================================================
# SCAFFOLD — callback on_train_batch_end + I/O de c_k/c_global
# ============================================================

def setup_scaffold(
    yolo: YOLO,
    work_dir: Path,
    cid: str,
) -> Tuple[Dict[str, float], Callable, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Carrega c_k local e c_global de disco, registra o callback Ultralytics
    `on_train_batch_end` que aplica a correção pós optimizer.step() usando o
    lr corrente do optimizer (respeita warmup + decay do Ultralytics).

    Retorna:
        batch_counter : dict {"cnt": int, "sum_lr": float}.
            - cnt: número total de batches processados
            - sum_lr: Σ_t η_t, denominador da Option II generalizada
        callback_fn   : função registrada, para remoção no teardown
        c_k           : estado de controle local carregado
        c_global      : estado de controle global carregado

    Importante: NÃO passamos um lr fixo. O callback lê
    `trainer.optimizer.param_groups[0]['lr']` a cada batch — esse é o lr
    EFETIVAMENTE aplicado pelo optimizer.step() daquele batch, então a
    correção SCAFFOLD usa o mesmo valor da step (NIID-Bench: ambos usam
    args.lr constante; aqui ambos usam o lr do schedule do Ultralytics).
    """
    c_k_path = work_dir / f"c_k_{cid}.pt"
    c_global_path = work_dir.parent / "c_global.pt"

    c_k = scaffold.load_or_init_c_k(c_k_path, yolo.model)
    c_global = scaffold.load_or_init_c_global(c_global_path, yolo.model)

    batch_counter: Dict[str, float] = {"cnt": 0, "sum_lr": 0.0}

    def on_train_batch_end(trainer):
        # lr corrente do optimizer = η_t aplicado nesta step. Ultralytics
        # ajusta param_groups[i]['lr'] antes do optimizer.step() durante
        # warmup, então no on_train_batch_end o valor reflete o lr usado.
        current_lr = float(trainer.optimizer.param_groups[0]["lr"])
        scaffold.apply_correction_inplace(trainer.model, c_k, c_global, current_lr)
        batch_counter["cnt"] += 1
        batch_counter["sum_lr"] += current_lr

    yolo.add_callback("on_train_batch_end", on_train_batch_end)
    return batch_counter, on_train_batch_end, c_k, c_global


def teardown_scaffold(yolo: YOLO, callback_fn: Callable) -> None:
    """Remove o callback registrado (cleanup do try/finally do cliente).
    Tolera ausência da chave/função."""
    try:
        yolo.callbacks["on_train_batch_end"].remove(callback_fn)
    except (KeyError, ValueError):
        pass


def finalize_scaffold(
    yolo: YOLO,
    work_dir: Path,
    cid: str,
    c_k: Dict[str, torch.Tensor],
    c_global: Dict[str, torch.Tensor],
    w_global_state: Dict[str, torch.Tensor],
    sum_lr: float,
) -> bytes:
    """Após o treino: atualiza c_k via Option II usando Σ_t η_t (acumulado
    no callback durante o treino), salva em disco, retorna delta_c
    serializado para enviar como metric do Flower.
    """
    c_k_path = work_dir / f"c_k_{cid}.pt"
    c_k_new = scaffold.update_c_k_option_ii(
        yolo.model, c_k, c_global, w_global_state, sum_lr
    )
    scaffold.save_c_k(c_k_path, c_k_new)
    delta_c = scaffold.compute_delta_c(c_k_new, c_k)
    return scaffold.encode_delta_c_metric(delta_c)


def server_update_c_global(
    results,
    c_global_path: Path,
    min_clients: int,
) -> None:
    """Lado servidor: agrega delta_c dos clientes e atualiza c_global em disco.

    Args:
        results: lista de (client_proxy, fit_res) do Flower.
        c_global_path: caminho do arquivo .pt.
        min_clients: N total (denominador da agregação).
    """
    deltas = []
    for _, fit_res in results:
        if fit_res.metrics and "delta_c" in fit_res.metrics:
            deltas.append(scaffold.decode_delta_c_metric(fit_res.metrics["delta_c"]))
    if not deltas:
        return

    # Inicializa c_global se não existir ainda
    if c_global_path.exists():
        c_global = torch.load(c_global_path, map_location="cpu")
    else:
        c_global = {
            k: torch.zeros_like(torch.from_numpy(v))
            for k, v in deltas[0].items()
        }

    c_global = scaffold.aggregate_delta_c_into_c_global(
        deltas, c_global, n_participating=len(deltas), n_total=min_clients
    )
    scaffold.save_c_global(c_global_path, c_global)


# ============================================================
# FedNova — callback contador + finalize com a_i / norm_grad
# ============================================================

def setup_fednova(yolo: YOLO) -> Tuple[Dict[str, float], Callable]:
    """Registra callback `on_train_batch_end` que conta `tau` (número total
    de batches) e captura o `momentum` corrente do optimizer.

    O cliente FedNova não modifica a loss nem aplica correção no treino —
    só treina FedAvg-like e devolve a_i + d_i.

    Retorna:
        batch_counter : dict {"cnt": int, "last_momentum": float}.
            - cnt: tau, número total de batches
            - last_momentum: momentum corrente do optimizer (Ultralytics
              aplica warmup_momentum→momentum nos primeiros 3 epochs,
              depois fica constante; capturamos o último valor visto,
              que após o warmup é o momentum estável usado em ~80% do treino)
        callback_fn   : para remoção no teardown

    Por que ler momentum do optimizer em vez de hiperparâmetro próprio?
    A fórmula a_i = (τ - ρ(1-ρ^τ)/(1-ρ))/(1-ρ) assume momentum constante.
    Em vez de exigir que o usuário passe --fednova-momentum casando com o
    momentum do Ultralytics, lemos o valor real do optimizer — robusto a
    mudanças de hiperparâmetro do trainer.
    """
    batch_counter: Dict[str, float] = {"cnt": 0, "last_momentum": 0.0}

    def on_train_batch_end(trainer):
        batch_counter["cnt"] += 1
        # Ultralytics ajusta momentum no warmup (linear de warmup_momentum
        # para momentum); capturar o último valor visto = momentum
        # pós-warmup estável.
        batch_counter["last_momentum"] = float(
            trainer.optimizer.param_groups[0].get("momentum", 0.0)
        )

    yolo.add_callback("on_train_batch_end", on_train_batch_end)
    return batch_counter, on_train_batch_end


def teardown_fednova(yolo: YOLO, callback_fn: Callable) -> None:
    """Remove o callback contador (cleanup do try/finally)."""
    try:
        yolo.callbacks["on_train_batch_end"].remove(callback_fn)
    except (KeyError, ValueError):
        pass


def finalize_fednova(
    yolo: YOLO,
    w_global_state: Dict[str, torch.Tensor],
    batch_counter: Dict[str, float],
) -> Tuple[float, bytes]:
    """Após o treino: calcula a_i e norm_grad d_i = (w_global - w_local) / a_i.

    Args:
        yolo: instância YOLO após o treino local.
        w_global_state: snapshot do state_dict global capturado ANTES do treino.
        batch_counter: dict {"cnt": tau, "last_momentum": ρ} preenchido pelo
                       callback de `setup_fednova`.

    Returns:
        (a_i, encoded_norm_grad_blob) — ambos prontos para enviar como
        Flower metrics.
    """
    tau = int(batch_counter["cnt"])
    momentum = float(batch_counter["last_momentum"])
    a_i = fednova.compute_a_i(tau, momentum)
    norm_grad = fednova.compute_norm_grad(yolo.model, w_global_state, a_i)
    return a_i, fednova.encode_norm_grad_metric(norm_grad)


# ============================================================
# MOON — 3 modelos vivos + hooks SPPF + monkey-patch loss
# ============================================================

def _register_sppf_hook(net: torch.nn.Module, bucket: Dict[str, torch.Tensor], key: str):
    """Registra forward hook na camada SPPF (idx 9 do backbone YOLOv8) que
    armazena a saída em `bucket[key]` para uso na contrastive loss.

    Retorna o handle do hook (chamar `.remove()` no teardown)."""
    sppf = net.model[_SPPF_LAYER_INDEX]
    def _hook(_module, _input, output):
        bucket[key] = output
    return sppf.register_forward_hook(_hook)


def setup_moon(
    yolo: YOLO,
    work_dir: Path,
    cid: str,
    mu: float,
    temperature: float,
) -> Tuple[Callable, Dict, list]:
    """Instala o MOON no trainer Ultralytics:

      1. Cria deep copies frozen do modelo global (snapshot atual do current
         após `set_params`) e do modelo prev (state_dict salvo no round
         anterior; se ausente, usa o global como prev → termo vira log(2)
         com gradiente ≈ 0).
      2. Registra forward hooks na SPPF dos 3 modelos, armazenando outputs
         num bucket compartilhado.
      3. Monkey-patch de `yolo.model.loss`:
            base, items = original_loss(batch, preds)
            with torch.no_grad():
                global_net(batch["img"])  # popula bucket["z_global"]
                prev_net(batch["img"])    # popula bucket["z_prev"]
            z_l = pool(bucket["z_local"])  # ← do forward que já rodou
            z_g = pool(bucket["z_global"])
            z_p = pool(bucket["z_prev"])
            return base + compute_contrastive_loss(z_l, z_g, z_p, mu, T), items

    Args:
        yolo: instância YOLO já com pesos globais carregados.
        work_dir: pasta do cliente para persistir `moon_prev_{cid}.pt`.
        cid: id do cliente (string).
        mu: peso do termo contrastivo (default MOON: 1 ou 5).
        temperature: T no softmax (default MOON: 0.5).

    Returns:
        original_loss : função de loss original (pra restauração no teardown).
        bucket        : dict compartilhado {z_local, z_global, z_prev} —
                        para inspeção/debug.
        hook_handles  : lista de handles para remoção no teardown.
    """
    device = next(yolo.model.parameters()).device

    # ---- snapshots frozen ----
    global_net = copy.deepcopy(yolo.model).to(device).eval()
    for p in global_net.parameters():
        p.requires_grad_(False)

    prev_path = work_dir / f"moon_prev_{cid}.pt"
    prev_state = moon.load_prev_net(prev_path, yolo.model)
    prev_net = copy.deepcopy(yolo.model).to(device).eval()
    if prev_state is not None:
        prev_net.load_state_dict(prev_state)
    for p in prev_net.parameters():
        p.requires_grad_(False)

    # ---- bucket compartilhado e hooks ----
    bucket: Dict[str, torch.Tensor] = {}
    handles = [
        _register_sppf_hook(yolo.model, bucket, "z_local"),
        _register_sppf_hook(global_net, bucket, "z_global"),
        _register_sppf_hook(prev_net,   bucket, "z_prev"),
    ]

    # ---- monkey-patch da loss ----
    original_loss = yolo.model.loss

    def loss_with_moon(batch, preds=None):
        base, items = original_loss(batch, preds)
        # No momento que a loss roda, `preds` já saiu do forward do current,
        # então bucket["z_local"] foi populado. Faltam os outros 2 forwards:
        img = batch["img"]
        with torch.no_grad():
            global_net(img)
            prev_net(img)
        z_l = moon.pool_to_vector(bucket["z_local"])
        z_g = moon.pool_to_vector(bucket["z_global"])
        z_p = moon.pool_to_vector(bucket["z_prev"])
        con = moon.compute_contrastive_loss(z_l, z_g, z_p, mu, temperature)
        return base + con, items

    yolo.model.loss = loss_with_moon

    # Mantém global_net e prev_net referenciados via closure pra não serem GC'd.
    # Retorna também na lista de handles pra permitir cleanup explícito.
    return original_loss, bucket, handles + [global_net, prev_net]


def teardown_moon(yolo: YOLO, original_loss: Callable, handles: list) -> None:
    """Restaura `model.loss` e remove forward hooks (cleanup do try/finally)."""
    yolo.model.loss = original_loss
    for h in handles:
        if hasattr(h, "remove"):
            try:
                h.remove()
            except Exception:
                pass


def finalize_moon(yolo: YOLO, work_dir: Path, cid: str) -> None:
    """Após o treino: salva o state_dict do cliente como prev_net para o
    próximo round (modelo do round t-1 no jargão MOON)."""
    moon.save_prev_net(work_dir / f"moon_prev_{cid}.pt", yolo.model)
