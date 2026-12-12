"""Convert main.tex into an editable Word file (single column) with pandoc + citeproc (IEEE CSL).
usage: python make_docx.py <paper_dir> <ieee.csl> <out.docx>"""
import os
import re
import subprocess
import sys

D, CSL, OUT = sys.argv[1:4]
s = open(os.path.join(D, "main.tex")).read()

# ---- front matter -------------------------------------------------------------------
title = re.search(r"\\title\{(.+?)\}\n", s).group(1)
abstract = re.search(r"\\begin\{abstract\}(.+?)\\end\{abstract\}", s, re.S).group(1)
keywords = re.search(r"\\begin\{IEEEkeywords\}(.+?)\\end\{IEEEkeywords\}", s, re.S).group(1).strip()
body = s[s.index("\\maketitle") + len("\\maketitle"):s.index("\\bibliographystyle")]

# ---- macro expansion / IEEE-specific commands -------------------------------------------
rep = [(r"\pa{}", "PropAlign"), (r"\pa", "PropAlign"), (r"\Prob", r"\mathbb{P}"), (r"\1", r"\mathbb{1}"),
       ("figure*", "figure"), (r"\footnotesize", ""), (r"\scriptsize", "")]
for a, b in rep:
    body = body.replace(a, b)
body = re.sub(r"\\IEEEPARstart\{(\w)\}\{(\w+)\}", lambda m: m.group(1) + m.group(2).lower(), body)
body = re.sub(r"\\textcircled\{\s*(\d)\}", r"(\1)", body)
body = re.sub(r"\\setlength\{\\tabcolsep\}\{[^}]*\}", "", body)
body = re.sub(r"\\includegraphics\[[^\]]*\]\{figures/([\w_]+)\.pdf\}", r"\\includegraphics[width=6in]{figures/\1.png}", body)
body = re.sub(r"\\includegraphics\[[^\]]*\]\{figures/([\w_]+)\.png\}", r"\\includegraphics[width=6in]{figures/\1.png}", body)

doc = (r"\documentclass{article}\usepackage{amsmath,amssymb,graphicx,booktabs}" "\n"
       rf"\title{{{title}}}\author{{First A. Author, Second B. Author, and Third C. Author}}" "\n"
       r"\begin{document}\maketitle" "\n"
       rf"\begin{{abstract}}{abstract}\end{{abstract}}" "\n"
       rf"\noindent\textbf{{Index Terms}}---{keywords}" "\n"
       r"\begin{figure}\centering\includegraphics[width=4in]{figures/fig_graphical_abstract.png}"
       r"\caption{Graphical abstract.}\end{figure}" "\n" + body +
       "\n\\section*{References}\n\\end{document}\n")
doc = doc.replace("PropAlign{}", "PropAlign")
doc = doc.replace("$^\\dagger$", "\u2020")
tmp = os.path.join(D, "_docx_tmp.tex")
open(tmp, "w").write(doc)
subprocess.run(["pandoc", tmp, "-f", "latex", "-o", OUT, "--citeproc", "--bibliography", os.path.join(D, "refs.bib"),
                "--csl", CSL, "--resource-path", D, "-M", "link-citations=true", "--number-sections"], check=True, cwd=D)
os.remove(tmp)
print("wrote", OUT)
