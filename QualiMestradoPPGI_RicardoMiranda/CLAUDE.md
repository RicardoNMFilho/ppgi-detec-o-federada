# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

LaTeX source for Ricardo Nogueira Miranda Filho's Master's qualifying-exam text (Qualificação de Mestrado, PPGI / IComp / UFAM), advised by Prof. Rosiane de Freitas Rodrigues. Title: *"Estratégias de Otimização para Aprendizado Federado sob Padrões Múltiplos de Assimetria de Dados em Sistemas Multi-UAV"*. The text is in **Portuguese (Brazil)**; keep new prose in pt-BR and avoid anglicisms unless the term is technical (then italicize).

There is no application code here. Edits are almost always to `.tex` files, `ref.bib`, or figures under [fig/](fig/).

## Build

`build.bat` at the root is Windows/MiKTeX-only and points at a hardcoded `C:\Users\nogue\...` path — do not use it on this Linux host. Build directly:

```bash
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex   # second pass resolves \ref / \cite cross-refs
```

The output is `main.pdf`. Bibliography uses **natbib + apalike** (set in [main.tex:179](main.tex#L179)) — cite with `\citep{...}` / `\citet{...}`, not raw `\cite`.

The document class is the local `ppgi-ufam-labotim2.cls` (a UFAM-customized fork of COPPE/UFRJ's `coppe.cls`). The older `ppgi-ufam-labotim.cls` is kept around but not used — `main.tex` loads `ppgi-ufam-labotim2` with options `[mscexam,pdftex]`.

A previous infinite-recursion bug in `ppgi-ufam-labotim2.cls` (signature block: `\eqparbox` + `\\` inside an environment that redefined `\\`) has been fixed; `\frontmatter` is now enabled in [main.tex](main.tex) and produces the examiners' approval page.

## Document structure

[main.tex](main.tex) is a thin shell that sets up packages and `\include`s the chapter files in this order:

1. [capIntroducao.tex](capIntroducao.tex) — Introdução
2. [capFundamentacao.tex](capFundamentacao.tex) — Fundamentação Teórica (Multi-UAV systems, data heterogeneity / skew taxonomy, object detection, FL)
3. [capProblemDefinition.tex](capProblemDefinition.tex) — *"Convergência Federada sob Assimetria de Dados em Enxames de UAVs"* (problem definition; **also contains** §3.4 Trabalhos Relacionados and §3.3 Aplicações)
4. [capResults.tex](capResults.tex) — Proposta Metodológica (datasets, scenarios, FL setup, metrics, schedule)
5. [capResultadosParciais.tex](capResultadosParciais.tex) — Resultados Parciais (currently a `\observar{PENDENTE...}` placeholder — see P2 below)
6. [capConclusao.tex](capConclusao.tex) — Considerações Finais

[capTrabalhosRelacionados.tex](capTrabalhosRelacionados.tex) **exists but is not `\include`d** — its content was absorbed into capProblemDefinition.tex §3.4 during the March/2026 advisor review. Don't re-add it to `main.tex` without checking [ALTERACOES_REVISAO.md](ALTERACOES_REVISAO.md) first.

Chapters cross-reference each other heavily via `\label{cap:...}` / `\label{sec:...}` / `\label{subsec:...}`. When renaming or moving a section, grep for its label across all `cap*.tex` to update `\ref` / `\autoref` sites — silent dangling refs render as "??" in the PDF.

## Revision tracking

[ALTERACOES_REVISAO.md](ALTERACOES_REVISAO.md) is the source of truth for the advisor-review workflow. It lists 16 applied corrections (Março/2026) and three open pendências:

- **P1** — figure captions: ensure `short caption` for List of Figures and verify placement.
- **P2** — write the Resultados Parciais chapter (currently a placeholder).
- **P3** — expand the FL-in-Multi-UAV paragraph in §3.4 and add a dedicated comparative table (algorithm × skew type × dataset × task × real UAV data).

Before declaring related-work or partial-results work "done," reconcile against this file and update it.

## Editing conventions

- **Custom revision macros** defined in [main.tex:65-67](main.tex#L65-L67): `\novo{...}` (blue, new text), `\tirar{...}` (red strikethrough, to be removed), `\observar{...}` (violet uppercase, "TODO/note for the author"). Use them for in-progress edits the advisor will see; remove them before final submission.
- The `red`, `green`, and `electricpurple` colors are redefined in `main.tex` — don't reintroduce `\usepackage[table,xcdraw]{xcolor}` or you'll re-trigger color clashes that are commented out in the preamble.
- Several packages are commented out in the preamble with notes like *"ESSA PACKAGE DÁ ERRO"* — those have known incompatibilities with the class file; do not uncomment without testing a full build.
- Use `\FloatBarrier` (from `placeins`) before sectioning if floats are drifting. The class already loads many graphics-related packages; prefer the existing toolchain over adding new ones.
- TikZ figures are inlined (e.g. the convergence concept plot in capProblemDefinition.tex) — `pgfplots` is pinned to `compat=1.18`.
