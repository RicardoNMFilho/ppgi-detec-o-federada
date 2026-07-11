# KDMiLe 2026 — paper

Submissão para o *Symposium on Knowledge Discovery, Mining and Learning*
(KDMiLe 2026), derivada do paper do ENIAC 2026 (`../eniac2026/`).

Usa o **template oficial do KDMiLe** (`kdmile.cls`, single-column A4) — não o
SBC.

## Como compilar

**Falta a classe oficial**, que não é redistribuída aqui. Baixe do template
Overleaf do KDMiLe e coloque nesta pasta:

- `kdmile.cls`
- `kdmile.bst`

Template: <https://www.overleaf.com/latex/templates/kdmile-symposium-on-knowledge-discovery-mining-and-learning/qjvchvfvsykz>

```bash
pdflatex -interaction=nonstopmode paper.tex
bibtex   paper
pdflatex -interaction=nonstopmode paper.tex
pdflatex -interaction=nonstopmode paper.tex
```

Alternativa: abra o template no Overleaf e cole o conteúdo de `paper.tex`,
copiando também `references.bib` e a pasta `fig/`.

## O que muda em relação ao ENIAC

O **conteúdo** (design experimental, resultados, números) é o mesmo do ENIAC;
mudam o formato e as regras do KDMiLe:

| Aspecto | ENIAC | KDMiLe (aqui) |
|---|---|---|
| Classe | `sbc-template.sty` | `kdmile.cls` |
| Revisão | double-anonymous | **single-blind (autores visíveis)** |
| Autores | omitidos | Ricardo N. M. Filho, Rosiane de Freitas (IComp/UFAM) |
| Metadados | resumo em inglês | título + resumo + `\keywords` em inglês; `\ccsdesc` |
| Agradecimentos | comentados | `\begin{bottomstuff}` (visíveis) |
| Limite | ~12 pág. | **≤ 8 páginas** |

## Cortes aplicados para caber em 8 páginas

Compila em **8 páginas** com a `kdmile.cls`/`kdmile.bst` oficiais (0 erros,
22 referências). Para chegar às 8 (partindo de 13):

- Removida a figura de exemplo do AU-AIR.
- Condensado o *Experimental Protocol* (tiradas minúcias: monkey-patching,
  fórmula Option~II do SCAFFOLD, lista de versões, fórmula de semente).
- Enxugados Related Work (6→4 parágrafos), a discussão de Resultados e o
  Final Remarks; parágrafo da hipótese compactado; removido o parágrafo-roteiro.

## Pendências

1. **Warnings do bibtex (cosméticos):** a `kdmile.bst` reclama de campos
   faltando em algumas entradas do `references.bib` (`address`/`location`,
   `publisher`, `volume`/`number`). Não quebram o build, mas para uma lista
   impecável vale completar esses campos.
2. **Prazo:** submissão KDMiLe 2026 foi 08/06/2026 (já passou em 09/07).
3. **Autoria e idioma:** confirmar nomes/ordem/afiliação; o corpo pode virar
   português mantendo título/resumo/keywords em inglês.
