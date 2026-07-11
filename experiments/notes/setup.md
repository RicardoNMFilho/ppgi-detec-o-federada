# Notas de instalação — 2026-05-07

## Hardware

- GPU: NVIDIA RTX 1000 Ada Generation Laptop GPU, 6141 MiB VRAM
- Driver: 580 (CUDA toolkit nominal 13.0; runtime usa cu121 wheels OK)
- CPU compute capability: 8.9 (Ada Lovelace)

## Miniforge

Instalado via `bash /tmp/Miniforge3.sh -b -p ~/miniforge3`.
- Versão do instalador: Miniforge3-26.3.2-0
- MD5 do .sh: eeb1a64f00ac25861197d7988e4599d5
- conda 26.3.2, mamba habilitado por padrão

Ativação: `source ~/miniforge3/etc/profile.d/conda.sh`.
`auto_activate_base = false` configurado.

## Env `niid-bench`

Criada via `mamba env create -f env/niid-bench.yml`. **Importante:**
o yml não funciona puro porque a combinação `pytorch (conda-forge, cuda120)` +
`torchvision (pytorch ch, cu121)` causa mismatch de ABI:

```
RuntimeError: operator torchvision::nms does not exist
```

**Solução aplicada:** removidos os pacotes do conda e instalados via pip
wheels oficiais cu121:

```bash
pip uninstall -y torch torchvision
mamba uninstall -y --force pytorch torchvision pytorch-cuda pytorch-mutex
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
```

Resultado: torch 2.3.1+cu121, torchvision 0.18.1+cu121, CUDA disponível.

**Verificação smoke**: `torch.randn(...) @ ...` na GPU + `torchvision.ops.nms`
funcionam. Capability 8.9 reconhecida.

## NIID-Bench

Clone com `--depth 1` em `repos/NIID-Bench/`, branch `ppgi-replication`.
HEAD: `61b901ab645e62391772e9898384c2c3485b7a6c`.

**Patches Torch 2.x:** nenhum necessário. Repositório já não usa
`torch._six`, `np.float`, `np.int`, `nn.functional.tanh`. Os dois
`torch.load(...)` em utils.py:636 e datasets.py:699 emitem warning de
`weights_only` mas funcionam (Torch 2.3.1 ainda aceita o default).

## Smoke tests

| Run | Configuração | Resultado | Tempo |
|---|---|---|---|
| 001_smoke_cpu | MNIST, simple-cnn, 2 partes, 2 rodadas, CPU | acc 97.17% → 98.23% | ~2 min |
| 002_smoke_gpu | CIFAR-10, simple-cnn, 10 partes, 2 rodadas, GPU | acc 10.02% → 11.48% (esperado p/ 2 epochs) | ~5 min |

Ambos com exit 0 e duas linhas `>> Global Model Test accuracy:` no log.
