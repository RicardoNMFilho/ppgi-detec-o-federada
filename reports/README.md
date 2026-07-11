# Relatórios Mensais de Atividades

**Aluno:** Ricardo Nogueira Miranda Filho
**Orientadora:** Prof.ª Rosiane de Freitas Rodrigues
**Programa:** Programa de Pós-Graduação em Informática (PPGI), IComp/UFAM — Mestrado
**Projeto:** Enxame de Veículos Autônomos Aéreos e Terrestres — Guiamento, Controle e Navegação (EVAAT-GCN) — IME, com apoio da FACC (bolsista DTI-B)
**Trabalho:** *Aprendizado Federado sob Padrões
Múltiplos de Assimetria de Dados em Sistemas Multi-UAV*

Registro das atividades desenvolvidas de outubro/2025 a julho/2026, com os
artefatos que comprovam cada etapa. As atividades cobrem revisão de
literatura, escrita da qualificação, desenvolvimento de código, desenho de
experimentos, execução e compilação de resultados, e escrita de artigos.

## Vínculo institucional e projeto

Este trabalho de mestrado é desenvolvido no âmbito do projeto **Enxame de
Veículos Autônomos Aéreos e Terrestres: Guiamento, Controle e Navegação
(EVAAT-GCN)**, do **Instituto Militar de Engenharia (IME)**, com apoio da
**Fundação de Apoio ao Desenvolvimento da Computação Científica (FACC)** —
seleção de bolsista na modalidade DTI-B.

O EVAAT-GCN visa um sistema integrado para controlar eficientemente
**múltiplos robôs heterogêneos** em ambientes **aéreo/terrestre**, com níveis
variados de automação, tomada de decisão em tempo real e segurança cibernética.
A contribuição desta pesquisa — **aprendizado federado sob assimetria de dados
em enxames de UAVs** — atende diretamente ao eixo de percepção/aprendizado
embarcado e de coordenação entre veículos heterogêneos do projeto: permite que
cada veículo treine detectores localmente, sem centralizar dados sensíveis, e
que o enxame convirja a um modelo comum apesar da heterogeneidade real entre as
plataformas.

## Índice

| Mês | Fase | Marco |
|---|---|---|
| [10/2025](2025-10.md) | Início e revisão inicial | Tema e questão de pesquisa definidos |
| [11/2025](2025-11.md) | Aprofundamento teórico | Algoritmos e taxonomia de assimetria mapeados |
| [12/2025](2025-12.md) | Datasets aéreos e detecção federada | Datasets e detectores selecionados |
| [01/2026](2026-01.md) | Escrita da qualificação (I) | Introdução e Fundamentação redigidas |
| [02/2026](2026-02.md) | Definição do problema e ambiente | Problema formalizado; ambiente montado |
| [03/2026](2026-03.md) | Revisão da orientadora | 16 correções aplicadas |
| [04/2026](2026-04.md) | Pipeline FL + YOLOv8 | Pipeline e particionadores prontos |
| [05/2026](2026-05.md) | Execução e submissão ENIAC | Bateria AU-AIR + ENIAC 2026 submetido (28/05) |
| [06/2026](2026-06.md) | Consolidação estatística | Matriz de 3 sementes fechada; KDMILE |
| [07/2026](2026-07.md) | Artigos, reprodutibilidade e enriquecimento | SBESC + Docker + figuras |

Cada relatório traz **artefatos como prova** (arquivos de código, figuras,
capturas de tela dos artigos e do texto, logs de corridas) e referencia os
**artigos revisados** (18 PDFs em `manuscripts/references/`) e o
**código** correspondente. As capturas e figuras usadas estão em
[`assets/`](assets/).

## Datasets revisados (visão geral)

O trabalho revisou e/ou empregou os seguintes conjuntos de dados; o detalhamento
está no relatório de [12/2025](2025-12.md):

| Dataset | Papel no trabalho | Referência |
|---|---|---|
| **AU-AIR** | Dataset principal (drone real, baixa altitude, telemetria) | `bozcan-2020-auair.pdf` |
| **VisDrone-DET** | 2º dataset (drone real, quase-nadir, cenas densas) | `zhu-2021-visdrone.pdf` |
| **MS-COCO** | Fonte dos pesos iniciais do YOLOv8-nano (\emph{transfer}) | — |
| **CIFAR-10** | Replicação de sanidade do NIID-Bench | `li-2022-niid-bench.pdf` |
| KITTI, nuImages, BDD100K | Revisados via trabalhos relacionados (veículos terrestres; descartados por não serem aéreos) | `quemeneur-2024-fedpylot.pdf` |
