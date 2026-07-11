# Alterações Realizadas — Revisão da Orientadora (Março/2026)

Documento de acompanhamento das correções aplicadas ao texto de qualificação
conforme os comentários da Prof.ª Rosiane de Freitas.

---

## Correções já aplicadas

### 1. Trabalhos Relacionados movidos para dentro do capítulo do Problema
- O capítulo independente "Trabalhos Relacionados" foi absorvido como seção (3.4) dentro do capítulo "Convergência Federada sob Assimetria de Dados em Enxames de UAVs".
- O arquivo `capTrabalhosRelacionados.tex` foi mantido no repositório mas removido do `\include` em `main.tex`.
- Referências cruzadas (`\ref{sec:related_work}`) atualizadas em todos os capítulos.

### 2. Nome explícito para o problema
- Título do capítulo alterado de "Definição do Problema" para **"Convergência Federada sob Assimetria de Dados em Enxames de UAVs"**.

### 3. Seção de Aplicações
- Nova seção 3.3 "Aplicações" adicionada ao capítulo do problema, com três cenários concretos: vigilância urbana, monitoramento ambiental e resposta a desastres.

### 4. Questão de Pesquisa reformulada
- Formato alterado de `\begin{quote}` para item em lista (`\begin{itemize}\item[\textbf{QP:}]`).
- Duas perguntas vagas ("de que maneira" / "quais") unificadas em uma única pergunta mensurável: *"Em que medida a coexistência de múltiplos padrões de assimetria de dados degrada o desempenho [...] e qual é a magnitude do ganho obtido por algoritmos não-baseline frente ao FedAvg?"*

### 5. Objetivo geral reescrito
- Verbo "investigar" substituído por **"quantificar"** e **"mensurar"** — verbos concretos e mensuráveis.

### 6. Considerações Finais sem subseções
- As três `\section` (Contribuições, Limitações, Próximos Passos) foram transformadas em parágrafos com marcadores em negrito (`\textbf{...}`), mantendo texto corrido.
- `\section*{Agradecimentos}` preservada.

### 7. Contribuições Esperadas — duplicação removida
- A seção "Contribuições Esperadas" que aparecia tanto na Introdução quanto nas Considerações Finais foi removida da Introdução.

### 8. Sistemas Multi-UAV (2.1) — consolidação
- 4 subseções fragmentadas (2.1.1–2.1.4) consolidadas em 2:
  - 2.1.1 "Arquitetura e Hardware de Enxames Aéreos"
  - 2.1.2 "Dados Visuais e Dinâmica Operacional"

### 9. Detecção de Objetos — imagem/vídeo e consolidação
- Seção renomeada para "Detecção de Objetos em Imagens e Vídeos".
- Parágrafo adicionado explicando que vídeo = sequência de frames, cada frame é uma imagem, e detectores operam sobre imagens individuais.
- 4 subseções consolidadas em 2:
  - 2.3.1 "Paradigmas e Métricas de Detecção"
  - 2.3.2 "Detecção em Domínio Aéreo e no Contexto Federado"

### 10. Trabalhos Relacionados — subseções removidas
- As 4 subseções (Surveys, FL em UAV, Mitigação, Síntese) foram transformadas em parágrafos com marcadores em negrito, sem entradas no sumário.

### 11. Capítulo de Resultados Parciais criado
- Novo capítulo 5 "Resultados Parciais" adicionado como penúltimo capítulo (antes das Considerações Finais), com placeholder `\observar{}` para preenchimento.

### 12. Heterogeneidade de Dados — reestruturação
- Título alterado de "Heterogeneidade de Dados e Skew Patterns" para **"Heterogeneidade de Dados e Padrões de Assimetria"** (sem estrangeirismos).
- Parágrafo introdutório adicionado justificando a seção como área independente de Sistemas Multi-UAV.
- 2 subseções criadas: "Formalização da Distribuição Conjunta" e "Taxonomia dos Padrões de Assimetria".
- Títulos dos `\paragraph` traduzidos para português (estrangeirismo em itálico entre parênteses).

### 13. Cronograma atualizado
- Linha "Implementação do pipeline FL + YOLO" desmembrada em duas:
  - "Pipeline FL + YOLO (v8-nano, v5s)"
  - "Pipeline FL + Faster R-CNN e RT-DETR"
- Linha de análise renomeada para "Análise comparativa (arquiteturas × algoritmos)".

### 14. Palavras-chave corrigidas
- Traduzidas para português, em ordem alfabética, separadas por ponto-e-vírgula, iniciais minúsculas.
- "Skew Patterns" → "padrões de assimetria de dados"; "Non-IID" → "não-IID".

### 15. Front matter habilitado
- `\frontmatter` descomentado em `main.tex`, gerando a página de aprovação da banca.
- Bug de recursão infinita na classe `ppgi-ufam-labotim2.cls` corrigido (bloco de assinaturas com `\eqparbox` + `\\` dentro de ambientes que redefiniam `\\`).

### 16. Parágrafo de estrutura do documento atualizado
- Reflete a nova organização com 6 capítulos, incluindo "Resultados Parciais" e a menção a aplicações e trabalhos relacionados dentro do capítulo do problema.

---

## Pendências

### P1. Ajuste em figuras
- Revisar figuras ao longo do texto: verificar se possuem `short caption` para a Lista de Figuras, se estão referenciadas corretamente e se o posicionamento está adequado.

### P2. Escrita do capítulo de Resultados Parciais
- O capítulo 5 foi criado com placeholder. Deve ser preenchido com:
  - Estado atual da implementação do pipeline (Flower + Ultralytics/YOLOv8-nano).
  - Resultado de sanidade do treino centralizado (baseline sem FL).
  - Execução preliminar de pelo menos 1 rodada FedAvg em cenário IID (C0).
  - Marcos concluídos vs. pendentes em formato de tabela.

### P3. Trabalhos Relacionados — expansão e quadro comparativo
**Comentário da orientadora:** *"Aprendizado Federado em Sistemas Multi-UAV — Muito pouco explorado... e a principal (ou uma das) contribuição do seu trabalho... se são poucos trabalhos, mesmo assim, explore e caracterize melhor... deve ter um quadro comparativo!!! E justamente, se já existem trabalhos com aprendizado federado para (Multi)UAV, precisa formular uma questão de pesquisa mais específica..."*

**Ações necessárias:**
1. Expandir o parágrafo "Aprendizado Federado em Sistemas Multi-UAV" na seção de Trabalhos Relacionados (3.4), detalhando cada trabalho com mais profundidade: o que propõem, que dataset usam, que tipo de heterogeneidade abordam, que tarefa avaliam, e quais são suas limitações.
2. Criar um **quadro comparativo** dedicado a esses trabalhos (similar à Tabela 3.1 já existente, mas focado exclusivamente nos trabalhos de FL + UAV), destacando as dimensões: algoritmo, tipo de skew, dataset, tarefa (classificação vs. detecção), dados reais de UAV (sim/não).
3. Revisar a Questão de Pesquisa para torná-la mais específica à luz dos trabalhos existentes — evidenciando exatamente o que este trabalho faz que os demais não fazem (múltiplos skews simultâneos + detecção + dados reais de drone).

---

## Rodada de Maio/2026 — Pivô do Desenho Experimental

Atualizações aplicadas após o avanço significativo do *pipeline* experimental.
A motivação central é o pivô do diferencial metodológico: de **"particionamento
por quantis de altitude ($K=5$)"** para **"particionamento natural por sessão
de voo ($K=8$)"**, ancorado na caracterização quantitativa de que as duas
famílias (Dirichlet sintético e natural por voo) são *ortogonais* no espaço
de *skew* (rótulos, *features*, quantidade).

### 17. capResultadosParciais — pivô para K=8 natural por voo
- §5.2 reescrita: título trocado para *"Particionamento Federado do AU-AIR:
  Dirichlet versus Natural por Sessão de Voo"*; texto agora explica $K=8$ a
  partir das 8 sessões reais do AU-AIR, com partição determinística (sem
  semente) e baseline Dirichlet com $\alpha \in \{0{,}3,\ 0{,}5\}$ × 3 sementes
  (6 partições).
- Figura t-SNE (`fig:auair_tsne_compare`) substituída pela nova figura
  quantitativa `fig:skew_map_quali` (`fig/results/skew_map_K8.png`), que
  reporta KL média em 3 dimensões de *skew* (rótulos, altitude em buckets de
  5 m, CoV de tamanho). KL ~150× via t-SNE (K=5) substituído por KL ~50× em
  altitude (K=8 natural), mais reprodutível e direto.
- §5.4 (Resultados Federados): o conjunto K=5 Dir(0,5) (FedAvg/FedProx/SCAFFOLD)
  agora é apresentado explicitamente como **calibração preliminar**, com
  apontamento para a bateria definitiva K=8 (natural + Dirichlet) em
  execução.
- §5.6 (Marcos): tabela reorganizada em 4 blocos (Infraestrutura, Validação,
  Preliminares K=5, Bateria definitiva K=8 em execução, Pós-qualificação),
  removendo "quantis de altitude" e adicionando "natural por sessão de voo
  K=8" + "Caracterização quantitativa de *skew*".
- Conclusões finais do capítulo reescritas para refletir a *ortogonalidade*
  Dirichlet vs natural como diferencial central.

### 18. capResults — proposta metodológica realinhada
- Tabela de cenários: adicionado **C8 — Composto Natural** (partição por
  sessão de voo no AU-AIR / por sequência no VisDrone).
- Novo parágrafo `\paragraph{Particionamento Natural por Voo (C8)}`
  formalizando a estratégia.
- Hiperparâmetros atualizados para refletir o que efetivamente está sendo
  executado: $K = \{5, 8, 10\}$, $T = 50$ rounds (não 100), $E = 1$ (não 5),
  batch $\in \{16, ..., 64\}$, AdamW com $\eta = 8{,}33\times10^{-4}$ (não
  SGD $0{,}01$), fração de clientes por round $= 1{,}0$ (não $0{,}5$), e
  esquema explícito de seed por round (`seed + 1000·t`).
- Novo parágrafo de framework/ambiente: versões exatas (Python 3.10.12,
  PyTorch 2.3.1+cu121, Ultralytics 8.4.53, Flower 1.30.0) e hardware
  (GTX 1080 Ti, 8 CPUs, 62 GB RAM).
- Cronograma 2026 deslocado em ~1 mês para refletir o estado atual; entradas
  para "Bateria definitiva AU-AIR $K=8$" e "Experimentos sobre VisDrone"
  separadas das primeiras integrações de detector.

### 19. capIntroducao — particionamento natural como contribuição
- Parágrafo de proposta atualizado: agora destaca explicitamente o
  particionamento natural por sessão de voo como **contribuição metodológica
  central**, com referência forward a `\ref{sec:res_auair_part}` (figura do
  skew map).
- Objetivo específico de caracterização da heterogeneidade ampliado para
  incluir a quantificação da assinatura de cada estratégia ao longo das 3
  dimensões.
- Objetivo específico de avaliação de algoritmos atualizado para mencionar
  "composta sintética e composta natural" como cenários a avaliar.

### 20. capConclusao — contribuições alinhadas
- Lista de contribuições esperadas expandida de 4 → 5 itens, com o novo
  item (iii) explicitando o particionamento natural por voo como
  diferencial *ortogonal* ao Dirichlet.
- Próximos passos reescritos: deixa de mencionar "implementar pipeline"
  (já feito) e passa a citar "conclusão da bateria 3-via em execução"
  como primeira atividade pós-qualificação.

### 21. Nova figura adicionada
- `fig/results/skew_map_K8.png` (cópia da figura gerada para o paper
  ENIAC2026 via `Experimentos/fed_yolo/scripts/plot_skew_map.py`).

---

## Pendências remanescentes (após rodada Maio/2026)

- **P1** (figuras) continua aberta.
- Todas as referências cruzadas (`\ref{sec:res_auair_part}`,
  `\ref{fig:skew_map_quali}`) foram verificadas: build limpo, sem
  `?`-references no PDF.

---

## Rodada de Maio/2026 (parte 2) — QP e Objetivos pós-feedback da orientadora

A orientadora enviou nova proposta de QP (duas partes) e objetivos
específicos (1-4 + dois entregáveis transversais). Esta rodada aplica essa
proposta com os trade-offs discutidos, fechando a pendência **P3** (parte
sobre formulação da QP).

### 22. capIntroducao — nova QP em duas partes e objetivos reformulados
- A QP única foi substituída por **QP\textsubscript{1}** (relação funcional
  intensidade-skew → degradação) e **QP\textsubscript{2}** (limiar crítico
  de viabilidade federada vs.\ treino local-only) — verbatim da orientadora.
- Objetivo geral reescrito: deixa de ser "quantificar" e passa a
  "analisar sistematicamente, identificar combinações robustas e
  estabelecer critérios de viabilidade frente ao treinamento local".
- Lista de objetivos específicos refeita (4 itens):
  1. Avaliar comparativamente FedAvg/FedProx/SCAFFOLD (núcleo; extensões
     futuras para FedNova/FedAvgM/MOON/Ditto sinalizadas como condicionais
     à disponibilidade experimental — trade-off de escopo).
  2. Identificar limiares críticos comparando FL contra **local-only** por
     cliente — responde diretamente à QP\textsubscript{2}.
  3. Formalizar o **IHc** (Índice de Heterogeneidade Composta) e usá-lo
     como classificador binário federadamente-viável vs.\ não-viável.
  4. Propor regra de decisão prática (heurística/árvore) entre FL,
     treino local puro e agregação por subgrupos.
- Dois entregáveis transversais mencionados (não como objetivos
  específicos): simulador configurável e guia de recomendações.

### 23. capResults — novas Seções §4.5 (Baselines) e §4.6 (IHc)
- Nova §4.5 *"Baselines: Centralizado e Local-only por Cliente"*:
  formaliza o teto centralizado (já reportado, mAP@$0{,}5 = 0{,}365$) e
  define o piso **local-only** com $\text{mAP}^{\text{local}}_{\text{melhor}}$
  e $\text{mAP}^{\text{local}}_{\text{médio}}$ + critério de viabilidade
  ($\text{mAP}^{\text{global}}_{\text{FL}} > \text{mAP}^{\text{local}}_{\text{melhor}}$).
- Nova §4.6 *"Índice de Heterogeneidade Composta (IHc)"*: define
  formalmente o IHc como combinação ponderada normalizada dos três KLs
  (label, feature, quantity), Equação~\ref{eq:ihc}; especifica pesos
  iniciais uniformes ($w_L = w_F = w_Q = 1/3$) e mecanismo de definição
  empírica do limiar $\text{IHc}^*$.
- §4.7 Métricas: adicionados (a) **pior cliente** $\min_k$mAP$_k$
  (worst-case fairness), (b) **federated gain** $\Delta = \text{mAP}_{\text{FL}}
  - \text{mAP}_{\text{melhor}}^{\text{local}}$ como métrica binária de
  viabilidade, e (c) correlação $\Delta\text{mAP} = f(\text{IHc})$ como
  resposta operacional à QP\textsubscript{1}.

### 24. capConclusao — 5 contribuições esperadas
- A lista de contribuições migrou de prosa contínua para enumeração
  formal de 5 itens (avaliação comparativa, natural por voo, baseline
  local-only, IHc, regra de decisão), refletindo os 4 objetivos +
  diferencial metodológico do particionamento natural.
- Entregáveis transversais (simulador, guia) movidos para parágrafo
  conclusivo separado.

### 25. Apresentação — slides de QP e Objetivos
- `Apresentação/Introducao/05-questao-pesquisa.tex`: substituído por
  dois `\begin{block}` (QP\textsubscript{1} e QP\textsubscript{2}).
- `Apresentação/Introducao/06-objetivos.tex`: lista de 4 objetivos
  específicos alinhada ao texto, com rodapé de entregáveis transversais.

### 26. Pendência fechada
- **P3** está agora completamente atendida: (i) parágrafos de
  Multi-UAV+FL expandidos (rodada de Março), (ii) quadro comparativo
  (tabela 3.1 + Venn diagram), (iii) QP reformulada como duas perguntas
  discrimináveis sob feedback da orientadora.

---

## Rodada de Maio/2026 (parte 3) — Remoção do quality-skew do escopo

Decisão metodológica: o \textit{quality-skew} (degradação de qualidade
da imagem via \emph{motion blur}, ruído, baixa resolução, compressão JPEG)
foi \textbf{retirado do escopo experimental} desta dissertação. Razões:

- AU-AIR é capturado por \textbf{uma única plataforma} de drone (sem
  variabilidade real de hardware óptico entre clientes naturais).
- VisDrone tem heterogeneidade entre sequências, mas \textbf{sem
  metadados sistemáticos de qualidade} por sequência que permitam
  particionar de forma defensável sem injeção sintética.
- A injeção sintética (\emph{blur} gaussiano, ruído, JPEG) contradiz
  o argumento central de fidelidade a dados reais.

### 27. capIntroducao — declaração explícita de \emph{quality} fora do escopo
- Parágrafo de proposta atualizado: enumera as 3 dimensões em escopo
  (\emph{label-}, \emph{feature-}, \emph{quantity-skew}) e justifica em
  uma frase a remoção do \emph{quality-skew} (postura de fidelidade a
  dados reais).
- QP\textsubscript{1} passa de 4 para 3 dimensões mencionadas.
- Objetivo geral idem.

### 28. capResults — tabela de cenários e parágrafos de simulação
- Tabela 4.1 \textit{Cenários} renumerada e refeita:
  - Antes: C0-C7 + C8 natural (8 cenários sintéticos com C3 quality e
    cenários compostos C5--C7 envolvendo quality).
  - Depois: **C0--C6** (7 cenários):
    - C0: IID
    - C1: Label Skew (Dirichlet $\alpha \in \{0{,}3,\ 0{,}5\}$)
    - C2: Feature Skew (\emph{buckets} de altitude / resolução nominal)
    - C3: Quantity Skew (razão $\geq 10{:}1$)
    - C4: Label + Feature
    - C5: Label + Feature + Quantity (composto sintético, 3 skews)
    - C6: Composto Natural por Voo (\emph{antigo C8})
- Parágrafo `\paragraph{Simulação de Quality Skew}` removido por
  completo.
- Novo parágrafo `\paragraph{Quality Skew --- fora do escopo}` no
  lugar, explicando a remoção e apontando como direção de trabalho
  futuro.
- Parágrafo `\paragraph{Particionamento Natural por Voo (C8)}`
  renumerado para `(C6)`.
- Caracterização da pesquisa (§4.1) e procedimentos metodológicos
  atualizados para citar 3 \emph{skews} em vez de 4.

### 29. capProblemDefinition — índice $H_k$ com 3 termos
- Equação $H_k = \lambda_L \hat{D}_{KL}^k + \lambda_F \hat{W}_1^k +
  \lambda_N (1 - \hat{n}_k)$ (removido $\lambda_Q \hat{\sigma}_k$).
- Texto adicional explicando que o \emph{quality skew} permanece na
  taxonomia formal da Seção 3.2 (\,$x_k = g_k(x^*)$\,) mas é deixado
  fora do índice operacional dos experimentos.
- A definição formal do IHc agregado (sobre o cenário inteiro
  $\mathcal{C}$) fica no Capítulo~\ref{cap:proposal}
  (Seção~\ref{sec:ihc}), também com 3 termos.

### 30. capFundamentacao — exemplo de coexistência
- Parágrafo de coexistência de \emph{skews} atualizado: drone urbano
  agora exemplifica \emph{label + feature + quantity} (não mais
  \emph{label + quality + feature}). Quality continua reconhecido na
  taxonomia teórica da seção (§2.2.2).
- Apêndice mental: a Figura `fig:skew_patterns` com 4 painéis (incluindo
  Quality) **permanece** pois ilustra a taxonomia da literatura; o
  texto deixa claro que Quality é fora do escopo desta dissertação.

### 31. main.tex resumo
- Resumo do trabalho ajustado: 3 \emph{skews}, particionamento natural
  por voo como diferencial, FedAvg/FedProx/SCAFFOLD como núcleo (sem
  os 7 algoritmos), local-only \emph{baseline} e IHc mencionados.

### 32. capResultadosParciais
- Caracterização do particionamento natural sobre VisDrone (§5.5):
  enumeração de \emph{skews} induzidos passou de 4 para 3.

### 33. Apresentação
- Slide `05-questao-pesquisa.tex`: QP\textsubscript{1} com 3
  \emph{skews}.
- Slide `ResultadosParciais/04-particionamento-auair.tex`: removida
  menção a \emph{feature/quality skew}; agora só \emph{feature skew}.
- Slide `ResultadosParciais/06-baseline-auair-classes.tex`: ponto cego
  reescrito de "quality skew implícito" para "label skew agregado".
- Slide `Fundamentacao/06-taxonomia-skews.tex` (já existia nota de
  escopo) permanece — apenas alinhado conceitualmente.

---

## Rodada de Maio/2026 (parte 4) — Aprofundamento de P3

Esta rodada fecha definitivamente a pendência **P3** com duas ações
adicionais solicitadas pela orientadora: detalhamento por trabalho na
seção de FL+Multi-UAV e quadro comparativo dedicado.

### 34. capProblemDefinition §3.4 — parágrafo "Aprendizado Federado em Sistemas Multi-UAV"
- Substituídos os dois parágrafos resumidos anteriores por **uma
  abertura + cinco parágrafos individuais**, um por trabalho, cada
  um com a mesma estrutura: \emph{proposta}, \emph{dataset/tarefa},
  \emph{heterogeneidade tratada}, \emph{limitação central}.
- Trabalhos detalhados (na ordem): \citet{zeng2020flsky},
  \citet{qu2021decentralizedfl}, \citet{tang2024multiuavfl},
  \citet{lim2023hierarchicalfl}, \citet{yang2025uavswarmfl}.
- A abertura explicita que a literatura específica é pequena --- e
  que essa escassez é em si uma das motivações centrais do trabalho
  ---, contextualizando o foco predominante na otimização de recursos
  em vez da robustez algorítmica frente à heterogeneidade dos dados.

### 35. capProblemDefinition — nova tabela dedicada `tab:fl_uav_detailed`
- Tabela comparativa **exclusivamente focada em FL aplicado a
  Multi-UAV**, separada da `tab:related_work` geral.
- Colunas: \emph{Trabalho (ano)}, \emph{Foco da proposta},
  \emph{Dataset/Tarefa}, \emph{Heterogeneidade tratada},
  \emph{Limitação central} --- mais granular que a tabela geral.
- Linha final destaca a posição desta dissertação (\emph{cellcolor}
  azul para distinguir).
- Atende diretamente ao pedido da orientadora: \emph{"deve ter um
  quadro comparativo!!! ... focado exclusivamente nos trabalhos de
  FL + UAV"}.

### 36. capProblemDefinition `tab:related_work` — linha "Este trabalho"
- Limpada referência remanescente a "Qual." (\emph{quality skew})
  para alinhar com a remoção da rodada anterior.
- Linha agora reflete o trade-off declarado: FedAvg/FedProx/SCAFFOLD
  como núcleo, extensões condicionais, e \emph{label-/feature-/quantity-skew}
  simultâneos sem injeção sintética.

### 37. P3 — pendência completamente fechada
- (a) Parágrafo Multi-UAV+FL **expandido** com detalhamento por
  trabalho (item 34).
- (b) **Quadro comparativo dedicado** criado (item 35).
- (c) QP **reformulada** em duas perguntas discrimináveis (rodada
  parte 2, item 22).

---

## Rodada de Maio/2026 (parte 5) — Revisão completa da Apresentação

Esta rodada reflete o estado atual do trabalho em todos os slides da
defesa de qualificação, alinhando-os com a quali já atualizada.

### 38. Apresentação/Proposta — atualização sistemática
- `01-visao-geral.tex`: diagrama agora mostra C0--C6 (era C0--C7),
  3 algoritmos no núcleo (era 7 famílias), 1 detector (era 4),
  baseline local-only + IHc no bloco de avaliação.
- `04-algoritmos.tex`: tabela com nova coluna **Fase**
  (\emph{Núcleo} vs.\ \emph{Extensão}); FedAvg/FedProx/SCAFFOLD
  destacados como núcleo em execução, demais sinalizados como
  pós-qualificação.
- `05-arquiteturas.tex`: coluna **Fase** análoga; YOLOv8-n como
  núcleo; reframe explícito de Faster R-CNN/RT-DETR como ``teto de
  capacidade'' (não-SWaP) em vez de ``objetos pequenos / sem NMS''.
  Removido bloco duplicado de `\acrofoot` deixado pela edição
  anterior (corrige \emph{Too many \}'s} no build).
- `06-hiperparametros.tex`: reescrito por completo --- valores reais
  ($T=50$, $E=1$, $B=16$--$64$, AdamW $\eta=8{,}33\times10^{-4}$),
  $K=\{5, 8, 10\}$, fração de clientes $=1{,}0$, seed-base $0$ com
  semente efetiva por \emph{round} $\text{seed}+1000\cdot t$, e
  rodapé com versões do ambiente e \emph{hardware}
  (GTX 1080 Ti 11~GB).
- `07-metricas-avaliacao.tex`: nova seção \emph{Viabilidade
  federada (QP\textsubscript{2})}; métricas \alert{pior cliente}
  ($\min_k \text{mAP}_k$), \alert{federated gain} ($\Delta$),
  \alert{drift pico--final}, e correlação $\Delta\text{mAP} =
  f(\text{IHc})$ como resposta à QP\textsubscript{1}.
- `08-cronograma-2026.tex`: linha ``Qualificação'' deslocada para
  Mai; entradas para ``Bateria AU-AIR $K=8$ em execução'',
  ``Experimentos sobre VisDrone'', ``Extensão algorítmica
  (FedNova/FedAvgM/MOON/Ditto)'' e ``Análise IHc'' separadas.

### 39. Apresentação/ResultadosParciais — atualização sistemática
- `04-particionamento-auair.tex`: \emph{framesubtitle} agora
  ``Particionamento natural por sessão de voo ($K=8$)'';
  destaca a estratégia natural como diferencial central, lista
  tamanhos exatos por cliente ($\{535, 1089, ..., 4902\}$).
- **`04b-skew-map.tex` (novo)**: slide adicional com a figura
  `skew_map_K8.png` (cópia da figura do paper ENIAC), comparativo
  Dirichlet × Natural em 3 painéis (label, feature em altitude,
  quantity), mensagem central de \emph{ortogonalidade} dos perfis
  de \emph{skew}.
- `06-marcos.tex`: tabela reorganizada em 4 blocos (Infraestrutura
  \& formalização / Validação / Bateria definitiva $K=8$ em
  execução / Pós-qualificação); ``Em curso'' antigo
  (NIID-Bench s2) marcado como concluído; ``Pendente'' antigo
  reorganizado por bloco realista.

### 40. Apresentação/ConsideracoesFinais — atualização sistemática
- `01-contribuicoes.tex`: 5 contribuições enumeradas alinhadas aos
  4 objetivos + entregáveis transversais; destaque para baseline
  local-only e IHc.
- `02-limitacoes.tex`: explicitada limitação de federação puramente
  matemática (1 GPU, sem rede real); listada limitação de escopo
  experimental (núcleo garantido vs.\ extensão condicional).
- `03-proximos-passos.tex`: priorização realista pós-qualificação,
  com finalização da bateria em execução como item 1, baseline
  local-only como item 2, e calibração do IHc / regra de decisão
  explicitada.

### 41. Apresentação/Convergencia — atualização sistemática
- `03-trabalhos-relacionados.tex`: \emph{alertblock} de
  posicionamento reescrito para refletir 3 \emph{skews} + partição
  natural + local-only + extensão condicional (não mais ``7 algos
  $\times$ 4 detectores'' como promessa); tabela final atualizada
  com escopo realista do trabalho.

### 42. Apresentação --- inclusão do novo slide
- `main.tex`: adicionado `\input{ResultadosParciais/04b-skew-map}`
  entre os slides 04 (particionamento AU-AIR) e 05 (\emph{baseline}
  centralizado). Apresentação cresceu de 58 para 59 \emph{frames}.
- Figura `skew_map_K8.png` copiada para
  `Apresentação/img/results/`.

## Rodada de Junho/2026 — Reescrita por capítulo pós-ENIAC

Após a submissão do paper ENIAC 2026 (28/05/2026), a qualificação
recebeu uma passada coerente em **ordem de leitura** para alinhar
o escopo a três algoritmos no núcleo experimental (FedAvg,
FedProx, SCAFFOLD), com FedNova, MOON, FedBN e FedDyn realocados
explicitamente como continuação pós-qualificação. As mudanças
abaixo padronizam vocabulário (sem `central`/`robusto`/`crucial`),
encurtam parágrafos e fecham a pendência **P3** com um parágrafo
dedicado ao FedPylot como trabalho mais próximo.

### 43. capIntroducao — QP1, Objetivo 1 e entregáveis para 3 algos
- QP1: lista de algoritmos reduzida de `(FedProx, SCAFFOLD,
  FedNova, MOON)` para `(FedProx, SCAFFOLD)`.
- Objetivo (1): `FedAvg, FedProx, SCAFFOLD, FedNova e MOON` →
  `FedAvg, FedProx e SCAFFOLD`.
- Entregáveis transversais: `cinco algoritmos federados` →
  `três algoritmos federados`, com menção explícita de FedNova,
  MOON, FedBN e FedDyn como extensão futura sob camada
  model-agnostic.

### 44. capFundamentacao — revisão pontual + §2.4.2
- §2.1.1: parágrafo de 5 frases dividido; `endereça as três
  limitações` → `motiva adaptações às três restrições`; remoção
  de `severas` em SWaP.
- §2.2.0: `campo de estudo central` → `linha de pesquisa
  relevante`; `algoritmos federados robustos` → `algoritmos
  federados que mitigam non-IID`.
- §2.2.2: clarificada contagem 3 vs.\ 4 dimensões (Temporal
  declarada fora do escopo experimental); Quantity skew expandido
  com explicação da amplificação pela agregação ponderada.
- §2.3.1: `adoção limitada` → `menos documentados`.
- §2.3.2: `reforça a necessidade dos algoritmos federados
  robustos` → `amplifica os desafios tratados na Seção
  \ref{sec:fed_learning}`.
- §2.4.2: novo parágrafo introduz **FedBN** e **MOON** como
  variantes do estado da arte para \emph{feature-skew}, declarando
  explicitamente que ficam fora do escopo experimental; tabela
  `tab:fl_algorithms` ganha linhas para FedBN e MOON; parágrafo
  final reposiciona o escopo dos 3 \emph{baselines} canônicos do
  trabalho.

### 45. capProblemDefinition — parágrafo dedicado ao FedPylot
- §3.4 ganha parágrafo dedicado a FedPylot
  \citep{quemeneur2024fedpylot} como trabalho mais próximo na
  dimensão algorítmica (FedAvg/FedProx/SCAFFOLD sobre YOLO),
  distinguindo-o em dois eixos: alvo veicular terrestre (não
  aéreo) e tratamento exclusivo de \emph{label-skew}.
- Tabela `tab:related_work`: linha desta proposta simplificada
  para `FedAvg, FedProx, SCAFFOLD` (sem `(núcleo); extensão para
  FedNova/FedAvgM/MOON/Ditto`); compromisso reduzido à execução
  efetiva.

### 46. capResults — caracterização, algoritmos e cronograma
- §Caracterização (C6): `Diferencial metodológico central` →
  `Operacionalização metodológica do trabalho`.
- Cronograma (tab:cronograma): reorganizado com data efetiva da
  submissão ENIAC (28/05/2026); execução de VisDrone e
  \emph{baseline local-only} antecipada; nova linha explícita
  para `Extensão algorítmica (FedNova, MOON, FedBN, FedDyn)` em
  Out--Nov/2026 como continuação.

### 47. capConclusao — discurso alinhado a 3 algos executados
- Parágrafo de abertura: `identificando combinações robustas` →
  `identificando combinações que mitigam client drift`.
- Item (iii) das contribuições: `limiar crítico` → `limiar`;
  `ponto central da QP2` → `ponto principal da QP2`.

### 48. Pendências reconciliadas
- **P3** (FL+UAV expansão e tabela comparativa) — **fechada** na
  rodada Maio/2026 (parte 2) e reforçada na rodada Junho/2026
  com parágrafo dedicado ao FedPylot.
- **P1** (figuras: \emph{short captions} e posicionamento) —
  segue aberta para passada final pré-defesa.
- **P2** (Resultados Parciais) — fechada na rodada Maio/2026
  (3 sementes na partição natural, narrativa pós-fix do SCAFFOLD,
  pendências pós-qualificação listadas).

### 49. Figuras de caracterização de datasets (Julho/2026)
- Adicionadas quatro figuras (todas pt-BR, com \emph{short caption},
  incluídas como PDF vetorial via extensão omitida):
  - `fig/visdrone_variety` — seis sequências do VisDrone-DET com caixas
    \emph{ground-truth} (visadas quase-nadir, cenas variadas); em
    capFundamentacao, junto de `fig:aerial_samples`.
  - `fig/auair_stats` e `fig/visdrone_stats` — descritores quantitativos
    (distribuição de classes, tamanho dos objetos, quantidade/densidade);
    na seção de datasets de capResults, com parágrafo comparativo.
  - `fig/auair_variety` — um quadro por sessão de voo do AU-AIR ordenado por
    altitude; em capResultadosParciais §5.2.3, motivando o \emph{feature-skew}
    antes do skew-map.
- Geradores reproduzíveis em `experimentos/analysis/quali_pt/` e
  `experimentos/analysis/plot_visdrone_variety.py` (dataset VisDrone-DET
  completo em `~/home/datasets/visdrone/task1/`).
- Reforça **P1** (todas as novas legendas têm \emph{short caption}).
