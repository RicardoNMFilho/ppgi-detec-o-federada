"""FedAvg (McMahan et al. 2017) - https://arxiv.org/abs/1602.05629

FedAvg não tem componentes algoritmo-específicos no cliente — apenas treina
localmente e envia os pesos. A agregação no servidor é média ponderada por
num_examples (n_i / total_n), que o flwr.server.strategy.FedAvg implementa
nativamente.

Conferência com NIID-Bench (experiments.py:872-925):
    fed_avg_freqs = [n_i / total_n]
    global_para[key] = Σ net_para[i][key] * fed_avg_freqs[i]

Esse módulo é stub — fica aqui para simetria com os outros e como ponto
único de citação/auditoria.
"""

NAME = "fedavg"
