#!/usr/bin/env python3
"""Consolida os relatórios mensais (Markdown) em um único PDF via xelatex.

Conversor sob medida para o subconjunto de Markdown usado nos relatórios:
cabeçalhos, listas (com/sem número), negrito/itálico/código, blocos de código,
imagens, tabelas e matemática ($...$ / $$...$$). Uso:

    python build_pdf.py           # gera reports_consolidated.pdf
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ["README.md", "2025-10.md", "2025-11.md", "2025-12.md", "2026-01.md",
         "2026-02.md", "2026-03.md", "2026-04.md", "2026-05.md", "2026-06.md",
         "2026-07.md"]

UNICODE = {
    "×": r"$\times$", "±": r"$\pm$", "≈": r"$\approx$", "≥": r"$\geq$",
    "≤": r"$\leq$", "→": r"$\to$", "∼": r"$\sim$", "≠": r"$\neq$",
    "·": r"$\cdot$", "√": r"$\surd$", "↦": r"$\mapsto$", "≃": r"$\simeq$",
    "α": r"$\alpha$", "β": r"$\beta$", "μ": r"$\mu$", "σ": r"$\sigma$",
    "Δ": r"$\Delta$", "Σ": r"$\Sigma$", "∈": r"$\in$", "•": r"$\bullet$",
}


def esc(t):
    t = t.replace("\\", r"\textbackslash{}")
    for a, b in [("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"),
                 ("^", r"\textasciicircum{}")]:
        t = t.replace(a, b)
    for a, b in UNICODE.items():
        t = t.replace(a, b)
    return t


def inline(t):
    slots = []

    def stash(s):
        slots.append(s)
        return f"\0{len(slots)-1}\0"

    # imagens inline não ocorrem; links [txt](url) -> txt
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)
    # protege matemática e código
    t = re.sub(r"\$[^$]+\$", lambda m: stash(m.group(0)), t)
    t = re.sub(r"`([^`]+)`", lambda m: stash(r"\texttt{" + esc(m.group(1)) + "}"), t)
    # escapa o resto
    t = esc(t)
    # negrito / itálico
    t = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", t)
    t = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\\textit{\1}", t)
    # restaura
    t = re.sub(r"\0(\d+)\0", lambda m: slots[int(m.group(1))], t)
    return t


def convert(md_lines, is_readme):
    out, i, n = [], 0, len(md_lines)
    in_list = False

    def close_list():
        nonlocal in_list
        if in_list:
            out.append(r"\end{itemize}")
            in_list = False

    while i < n:
        line = md_lines[i].rstrip("\n")
        s = line.strip()

        # bloco de código (ou LaTeX bruto via ```{=latex})
        if s.startswith("```"):
            close_list()
            raw = "{=latex}" in s
            i += 1
            code = []
            while i < n and not md_lines[i].strip().startswith("```"):
                code.append(md_lines[i].rstrip("\n"))
                i += 1
            i += 1
            if raw:
                out.extend(code)
            else:
                out.append(r"\begin{lstlisting}")
                out.extend(code)
                out.append(r"\end{lstlisting}")
            continue

        # imagem (linha própria)
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", s)
        if m:
            close_list()
            alt, path = m.group(1), m.group(2)
            out.append(r"\begin{center}")
            out.append(r"\includegraphics[width=0.92\textwidth,height=8.2cm,"
                       r"keepaspectratio]{%s}" % path)
            if alt:
                out.append(r"\\[-0.2em]{\footnotesize\itshape %s}" % inline(alt))
            out.append(r"\end{center}")
            i += 1
            continue

        # tabela
        if s.startswith("|") and i + 1 < n and re.match(r"^\|[\s:|-]+\|?\s*$",
                                                        md_lines[i+1].strip()):
            close_list()
            header = [c.strip() for c in s.strip("|").split("|")]
            ncol = len(header)
            rows = []
            i += 2
            while i < n and md_lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in
                             md_lines[i].strip().strip("|").split("|")])
                i += 1
            colspec = "@{}" + "l" * ncol + "@{}"
            out.append(r"\vspace{0.3em}\par\noindent\resizebox{\textwidth}{!}{%")
            out.append(r"\begin{tabular}{%s}" % colspec)
            out.append(r"\toprule")
            out.append(" & ".join(r"\textbf{%s}" % inline(c) for c in header)
                       + r" \\")
            out.append(r"\midrule")
            for r in rows:
                r = (r + [""] * ncol)[:ncol]
                out.append(" & ".join(inline(c) for c in r) + r" \\")
            out.append(r"\bottomrule\end{tabular}}")
            out.append(r"\vspace{0.4em}\par")
            continue

        # cabeçalhos
        if s.startswith("### "):
            close_list()
            out.append(r"\subsubsection*{%s}" % inline(s[4:]))
            i += 1
            continue
        if s.startswith("## "):
            close_list()
            out.append(r"\subsection*{%s}" % inline(s[3:]))
            i += 1
            continue
        if s.startswith("# "):
            close_list()
            if is_readme:
                out.append(r"\subsection*{%s}" % inline(s[2:]))
            else:
                out.append(r"\section{%s}" % inline(s[2:]))
            i += 1
            continue

        # matemática em display: $$ ... $$
        if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
            close_list()
            out.append(r"\[ %s \]" % s[2:-2].strip())
            i += 1
            continue

        # bloco de metadados (**Campo:** valor) — cada campo em sua própria linha
        if re.match(r"^\*\*[^*]+:\*\*", s):
            close_list()
            fields = []
            while i < n:
                ss = md_lines[i].strip()
                if not re.match(r"^\*\*[^*]+:\*\*", ss):
                    break
                cur = ss
                i += 1
                while i < n:
                    cont = md_lines[i].strip()
                    if (cont and not re.match(r"^\*\*[^*]+:\*\*", cont)
                            and cont[0] not in "#-|$!`"):
                        cur += " " + cont
                        i += 1
                    else:
                        break
                fields.append(inline(cur))
            out.append(" \\\\\n".join(fields))
            out.append("")
            continue

        # itens de lista: - ...  ou  N. ...  ou  N–M. ...
        mb = re.match(r"^(\s*)-\s+(.*)$", line)
        mn = re.match(r"^(\s*)(\d[\d.–-]*)\.\s+(.*)$", line)
        if mb or mn:
            if not in_list:
                out.append(r"\begin{itemize}")
                in_list = True
            if mb:
                out.append(r"\item %s" % inline(mb.group(2)))
            else:
                out.append(r"\item[%s.] %s" % (mn.group(2), inline(mn.group(3))))
            i += 1
            continue

        # linha em branco
        if not s:
            close_list()
            out.append("")
            i += 1
            continue

        # parágrafo
        close_list()
        out.append(inline(s))
        i += 1

    close_list()
    return "\n".join(out)


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[a4paper,margin=2.4cm]{geometry}
\usepackage{fontspec}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{listings}
\usepackage{xcolor}
\usepackage{amsmath,amssymb}
\usepackage[hidelinks]{hyperref}
\graphicspath{{./}}
\renewcommand{\contentsname}{Sumário}
\definecolor{codebg}{gray}{0.95}
\lstset{basicstyle=\ttfamily\footnotesize,breaklines=true,frame=single,
  backgroundcolor=\color{codebg},columns=fullflexible,keepspaces=true,
  xleftmargin=0.5em,framesep=4pt}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.5em}
\renewcommand{\arraystretch}{1.15}
\title{\vspace{-1.5em}Relatórios Mensais de Atividades\\[0.3em]
  {\large Estratégias de Otimização para Aprendizado Federado sob Padrões
  Múltiplos de Assimetria de Dados em Sistemas Multi-UAV}}
\author{Ricardo Nogueira Miranda Filho\\
  {\normalsize Orientadora: Prof.\textsuperscript{a} Rosiane de Freitas Rodrigues}\\
  {\normalsize Programa de Pós-Graduação em Informática (PPGI) --- IComp/UFAM}\\[0.4em]
  {\normalsize Projeto EVAAT-GCN --- Enxame de Veículos Autônomos Aéreos e
  Terrestres}\\
  {\normalsize Instituto Militar de Engenharia (IME) --- apoio FACC (31\textsuperscript{a} Chamada)}}
\date{Outubro/2025 --- Julho/2026}
\begin{document}
\maketitle
\thispagestyle{empty}
\tableofcontents
\clearpage
"""


def main():
    body = []
    for name in ORDER:
        lines = (HERE / name).read_text(encoding="utf-8").splitlines(keepends=True)
        conv = convert(lines, is_readme=(name == "README.md"))
        # cada relatório mensal começa em página nova (nunca dois meses na
        # mesma página); o README fica na primeira página após o sumário.
        if name != "README.md":
            body.append(r"\clearpage")
        body.append(conv)
    tex = PREAMBLE + "\n\n".join(body) + "\n\\end{document}\n"
    out = HERE / "reports_consolidated.tex"
    out.write_text(tex, encoding="utf-8")
    print(f"[ok] {out}")


if __name__ == "__main__":
    main()
