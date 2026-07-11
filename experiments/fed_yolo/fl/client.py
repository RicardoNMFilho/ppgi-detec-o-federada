"""Flower client: local YOLOv8 training with per-algorithm dispatch.

``YoloClient.fit`` applies the global weights, installs the algorithm-specific
hook/callback (via ``ultralytics_glue``), runs one Ultralytics ``train`` call,
cleans up, and returns the updated weights plus any algorithm-specific metrics.
Each algorithm reads only its own keys from ``algo_params`` — nothing is shared.
"""
import shutil
from pathlib import Path
from typing import Optional, Tuple

import flwr as fl
from flwr.common import Context, NDArrays
from ultralytics import YOLO

from _env import FED
import ultralytics_glue as glue
from weights import get_params, set_params


class YoloClient(fl.client.NumPyClient):
    def __init__(self, cid: str, data_yaml: Path, work_dir: Path,
                 base_model: str, local_epochs: int, batch: int, imgsz: int,
                 seed: int, algorithm: str = "fedavg",
                 algo_params: Optional[dict] = None,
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
        # parâmetros do próprio algoritmo (ver fl_core/algorithms/params.py);
        # cada algoritmo lê só as suas chaves — nada é compartilhado.
        self.algo_params = dict(algo_params or {})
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
            original_loss = glue.install_fedprox_hook(
                self.model, self.algo_params["mu"])
        elif self.algorithm == "scaffold":
            scaffold_counter, scaffold_cb, c_k, c_global = glue.setup_scaffold(
                self.model, self.work_dir, self.cid
            )
        elif self.algorithm == "fednova":
            fednova_counter, fednova_cb = glue.setup_fednova(self.model)
        elif self.algorithm == "moon":
            original_loss, _moon_bucket, moon_handles = glue.setup_moon(
                self.model, self.work_dir, self.cid,
                mu=self.algo_params["mu"],
                temperature=self.algo_params["temperature"],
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
                   algorithm: str = "fedavg",
                   algo_params: Optional[dict] = None,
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
            algorithm=algorithm, algo_params=algo_params,
            optimizer=optimizer, lr0=lr0, close_mosaic=close_mosaic,
        ).to_client()
    return client_fn
