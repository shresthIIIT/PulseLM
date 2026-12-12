"""Write the result tables of the paper from the results JSON into main.tex (between %<NAME> markers).
usage: python make_tables.py <results_pulselm.json> <results_coverage.json> <main.tex>"""
import json
import re
import sys

R = json.load(open(sys.argv[1]))
COV = json.load(open(sys.argv[2]))["new"]
TEX = sys.argv[3]
SHORT = {"heart_rate_category": "HR", "blood_pressure_category": "BP stage", "hrv_sdnn_category": "SDNN",
         "hrv_rmssd_category": "RMSSD", "hrv_pnn50_category": "pNN50", "rr_category": "Resp.\\ rate",
         "spo2_category": "SpO$_2$", "af_label": "AF", "arrhythmia_category": "Arrhythmia", "sdb_label": "SDB",
         "sqi_category": "SQI", "stress_label": "Affect"}
DEFINED = list(SHORT)[:7]
NAMED = list(SHORT)[7:]
f3 = lambda v: f"{v:.3f}".lstrip("0") if v == v else "--"
M = R["main"]
METHODS = [("Chance", "Chance"), ("CLIP-style (zero-shot)", "CLIP"), ("PropAlign (zero-shot)", "\\pa"),
           ("PropAlign (10-shot cut-points)*", "10-shot$^\\dagger$"), ("Supervised CE*", "Sup.$^\\dagger$")]
METHODS = [(k, n) for k, n in METHODS if k in M]
ZS = [k for k, _ in METHODS if k in ("CLIP-style (zero-shot)", "PropAlign (zero-shot)")]


def row(label, key, cov=True):
    vals = {k: M[k][key]["bal_acc"] if key in M[k] else float("nan") for k, _ in METHODS}
    best = max(ZS, key=lambda k: vals[k])
    cells = [f"\\textbf{{{f3(vals[k])}}}" if k == best else f3(vals[k]) for k, _ in METHODS]
    c = COV.get(key, {})
    pre = [f3(c["coverage"]), f3(c["agreement"])] if cov and c else ["", ""]
    return " & ".join([label] + pre + cells) + r"\\"


lines = [r"\begin{tabular}{@{}l" + "cc" + "c" * len(METHODS) + "@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{Compiler} & \multicolumn{" + str(len(METHODS)) + r"}{c}{Balanced accuracy}\\",
         r"\cmidrule(lr){2-3}\cmidrule(l){4-" + str(3 + len(METHODS)) + "}",
         "Category & Cov. & Agr. & " + " & ".join(n for _, n in METHODS) + r"\\", r"\midrule"]
lines += [row(SHORT[c], c) for c in DEFINED if c in M["PropAlign (zero-shot)"]]
lines += [r"\midrule"] + [row(SHORT[c], c) for c in NAMED if c in M["PropAlign (zero-shot)"]]
lines += [r"\midrule", row("Mean, defined", "mean_defined", False), row("Mean, named", "mean_named", False),
          row("Mean, all 12", "mean", False)]
ci = R["main_ci"]
lines += ["\\quad 95\\% CI ($\\pm$) & & & " + " & ".join(f"{f3((ci[k][1] - ci[k][0]) / 2)}" for k, _ in METHODS) + r"\\",
          r"\bottomrule", r"\end{tabular}"]
TAB_MAIN = "\n".join(lines)

A = R.get("ablations", {})
abl_rows = [("propalign_base", "Full \\pa{} ($\\lambda{=}5$)"), ("propalign_nocrps", "$-$ CRPS term ($\\lambda{=}0$)"),
            ("regress_base", "Point regression (Huber)"), None,
            ("propalign_coarse50", "Vague text, 50\\,\\%"), ("propalign_coarse90", "Vague text, 90\\,\\%"),
            ("regress_coarse90", "Regression + vague 90\\,\\%"), None,
            ("propalign_n10k", "Data: 10\\,k windows"), ("propalign_n40k", "Data: 40\\,k windows")]
cols = [("zs_bal_acc_defined", "Def.", max, 3), ("zs_bal_acc", "All", max, 3), ("hr", "HR", min, 2),
        ("sdnn", "SDNN", min, 1), ("sbp", "SBP", min, 1), ("query_auroc", "Query", max, 3), ("ece", "ECE", min, 3)]


def val(t, c):
    if c in ("hr", "sdnn", "sbp"):
        return A[t]["concepts"].get(c, {}).get("mae", float("nan"))
    return A[t][c] if A[t][c] is not None else float("nan")


best = {c: f([val(t, c) for t in A]) for c, _, f, _ in cols} if A else {}
lines = [r"\begin{tabular}{@{}l" + "c" * len(cols) + "@{}}", r"\toprule",
         "Variant & " + " & ".join(n for _, n, _, _ in cols) + r"\\", r"\midrule"]
for r_ in abl_rows:
    if r_ is None:
        lines.append(r"\midrule"); continue
    t, lab = r_
    if t not in A:
        continue
    cells = []
    for c, _, _, d in cols:
        v = val(t, c)
        s = f"{v:.{d}f}"
        s = s.lstrip("0") if d == 3 else s
        cells.append(f"\\textbf{{{s}}}" if abs(v - best[c]) < 1e-12 else s)
    lines.append(" & ".join([lab] + cells) + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
TAB_ABL = "\n".join(lines)

s = open(TEX).read()
for name, body in [("TAB-MAIN", TAB_MAIN), ("TAB-ABL", TAB_ABL)]:
    pat = re.compile(rf"(%<{name}>\n).*?(%</{name}>)", re.S)
    if pat.search(s):
        s = pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), s)
open(TEX, "w").write(s)
print(TAB_MAIN); print(TAB_ABL)
