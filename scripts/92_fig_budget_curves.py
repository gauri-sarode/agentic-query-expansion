"""Budget-curve figure for the SIGIR paper from docs/depth_signal_followup.json
(analysis A of configs/depth_signal_followup_precommit.json).

Writes paper_sigir/fig_budget_curves.tex (pgfplots).

Usage: .venv/bin/python scripts/92_fig_budget_curves.py
"""

import json
from pathlib import Path

r = json.loads(Path("docs/depth_signal_followup.json").read_text())
STYLE = {"oracle": ("black, densely dotted", "oracle"), "random": ("gray", "random"),
         "S": ("red!75!black, mark=*", "failure gate"), "BQ_delta": ("orange!80!black, dashed", "BERT-QPP$_\\Delta$"),
         "Probe20": ("blue!70!black, mark=square*", "Probe20"), "Mono_cheap": ("violet, mark=triangle*", "Cheap"),
         "Mono_cheapD": ("green!50!black, mark=diamond*, very thick", "Cheap+D")}
TITLE = {"nq": "NQ$^\\dagger$", "hotpotqa": "HotpotQA$^\\dagger$", "scidocs": "SCIDOCS (conf.)", "quora": "Quora$^\\dagger$ (conf.)"}

out = ["\\begin{figure*}[t]", "\\centering",
       "\\pgfplotsset{bcplot/.style={width=0.27\\textwidth, height=3.6cm, xmin=0, xmax=1, xtick={0,0.25,0.5,0.75,1},"
       " xticklabels={0,25,50,75,100}, xlabel={budget (\\% reranked)}, xlabel style={font=\\footnotesize},"
       " ticklabel style={font=\\scriptsize}, title style={font=\\footnotesize}, ylabel style={font=\\footnotesize},"
       " mark size=1pt, line width=0.6pt, grid=major, grid style={gray!20}, mark repeat=4,"
       " scaled y ticks=false, yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2}}}"]
for j, c in enumerate(("nq", "hotpotqa", "scidocs", "quora")):
    cv = r[c]["curve"]
    opts = f"bcplot, title={{{TITLE[c]}}}" + (", ylabel={gain in nDCG@10}" if j == 0 else "")
    if j == 0:
        opts += ", legend columns=7, legend style={font=\\scriptsize, at={(0,1.25)}, anchor=south west, draw=none}"
    out += ["\\begin{tikzpicture}", f"\\begin{{axis}}[{opts}]"]
    for k, (sty, lab) in STYLE.items():
        pts = " ".join(f"({b},{v:.4f})" for b, v in zip([0.0] + cv["b"], [0.0] + cv[k]))
        out.append(f"\\addplot[{sty}] coordinates {{{pts}}};")
        if j == 0:
            out.append(f"\\addlegendentry{{{lab}}}")
    out += ["\\end{axis}", "\\end{tikzpicture}" + ("\\hfill" if j < 3 else "")]
out += ["\\caption{Routing gain (mean $\\Delta$ per query) as the share of reranked queries grows, test. Headline",
        "numbers average the gain at $10$, $25$, $50$ and $75\\%$. $^\\dagger$ possible bi-encoder training exposure;",
        "conf.: pre-registered confirmation corpus.}", "\\label{fig:curves}", "\\end{figure*}"]
Path("paper_sigir/fig_budget_curves.tex").write_text("\n".join(out) + "\n")
print("wrote paper_sigir/fig_budget_curves.tex")
