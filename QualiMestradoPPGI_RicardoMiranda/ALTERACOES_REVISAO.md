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
