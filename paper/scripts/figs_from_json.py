"""Result figures that depend only on the results JSON (zero-shot bars, efficiency, ablations).
Called from analysis.py; can be re-run alone:  python figs_from_json.py results_paper.json figures"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False})
COL = {"chance": "#b9bec5", "majority": "#8d949c", "clip": "#e1a03c", "propalign": "#2b5c8a",
       "kshot": "#6aa2d4", "supervised": "#3d8b5d", "regress": "#c0504d"}
CAT_SHORT = {"heart_rate_category": "HR", "blood_pressure_category": "BP stage", "hrv_sdnn_category": "SDNN",
             "hrv_rmssd_category": "RMSSD", "spo2_category": "SpO$_2$"}
CATS = list(CAT_SHORT)


def make(R, FIG):
    def save(fig, name):
        fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(FIG, name + ".png"), dpi=400, bbox_inches="tight")
        plt.close(fig)

    # Fig: zero-shot QA
    meths = [("Chance", COL["chance"]), ("CLIP-style (zero-shot)", COL["clip"]), ("PropAlign (zero-shot)", COL["propalign"]),
             ("PropAlign (10-shot cut-points)*", COL["kshot"]), ("Supervised CE*", COL["supervised"])]
    fig, ax = plt.subplots(figsize=(3.5, 2.25))
    xs = np.arange(len(CATS) + 1); w = 0.16
    for j, (m, c) in enumerate(meths):
        vals = [R["main"][m][k]["bal_acc"] for k in CATS] + [R["main"][m]["mean"]["bal_acc"]]
        ax.bar(xs + (j - 2) * w, vals, w, color=c, label=m.replace("*", "$^\\dagger$"), lw=0)
        lo, hi = R["main_ci"][m]
        ax.errorbar(xs[-1] + (j - 2) * w, vals[-1], yerr=[[vals[-1] - lo], [hi - vals[-1]]], color="#333", lw=0.8,
                    capsize=1.5)
    ax.set_xticks(xs); ax.set_xticklabels([CAT_SHORT[k] for k in CATS] + ["Mean (95% CI)"])
    ax.set_ylabel("Balanced accuracy"); ax.set_ylim(0, 1.0); ax.axvline(len(CATS) - 0.5, color="#ccc", lw=0.6)
    ax.tick_params(axis="x", labelsize=6.5); ax.set_xticklabels([CAT_SHORT[k] for k in CATS] + ["Mean"])
    ax.legend(ncol=2, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, 1.27), frameon=False, columnspacing=0.8,
              handlelength=1.2)
    save(fig, "fig_zeroshot")


    # Fig: label efficiency + reliability (single column)
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.75), gridspec_kw={"wspace": 0.55})
    ax = axs[0]
    kk = sorted(R["kshot_curve"], key=float); mu = [np.mean(R["kshot_curve"][k]) for k in kk]; sd = [np.std(R["kshot_curve"][k]) for k in kk]
    ax.errorbar([float(k) for k in kk], mu, yerr=sd, color=COL["kshot"], marker="o", ms=3, lw=1.1, capsize=2, label="k-shot cut-points")
    ax.axhline(R["main"]["PropAlign (zero-shot)"]["mean"]["bal_acc"], color=COL["propalign"], lw=1, label="PropAlign zero-shot")
    ax.axhline(R["main"]["Supervised CE*"]["mean"]["bal_acc"], color=COL["supervised"], lw=1, ls="--", label="Supervised (80k)")
    ax.axhline(R["main"]["CLIP-style (zero-shot)"]["mean"]["bal_acc"], color=COL["clip"], lw=1, ls=":", label="CLIP-style")
    ax.set_xscale("log"); ax.set_xlabel("labels per class (k)"); ax.set_ylabel("mean balanced acc.")
    ax.set_ylim(0.31, 0.67); ax.legend(fontsize=4.6, loc="lower right", bbox_to_anchor=(1.03, -0.02), frameon=False); ax.set_title("Label efficiency", fontsize=7)
    ax = axs[1]
    cx, cy, cn = zip(*R["reliability"])
    ax.bar(cx, cy, width=0.08, color=COL["propalign"], alpha=0.8, lw=0)
    ax.plot([0, 1], [0, 1], color="#999", ls="--", lw=0.7)
    ax.set_xlabel("answer probability"); ax.set_ylabel("observed accuracy")
    ax.set_title(f"Calibration (ECE {R['answer_ece']:.3f})", fontsize=7)
    save(fig, "fig_efficiency")

    # Fig: ablations -- (a) robustness to vague text, (b) per-variant answer quality vs calibration
    if "ablations" in R and all(t in R["ablations"] for t in ["propalign_base", "regress_base"]):
        A = R["ablations"]
        fig, axs = plt.subplots(1, 3, figsize=(7.16, 1.9), gridspec_kw={"wspace": 0.95, "width_ratios": [1, 1, 1.1]})
        ax = axs[0]
        for kind, tags, col, lab in [("pa", [("propalign_base", 0), ("propalign_coarse50", 50), ("propalign_coarse90", 90)],
                                      COL["propalign"], "PropAlign (set-censored)"),
                                     ("rg", [("regress_base", 0), ("regress_coarse90", 90)], COL["regress"],
                                      "Point regression")]:
            pts = [(x, A[t]["zs_bal_acc"]) for t, x in tags if t in A]
            ax.plot(*zip(*pts), "o-", color=col, label=lab, ms=3.5)
        ax.set_xlabel("% numeric HR/BP statements\nreplaced by category words"); ax.set_ylabel("zero-shot mean bal. acc.")
        ax.legend(fontsize=5.8, frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.42)); ax.set_title("Robustness to vague language", fontsize=7)
        ax = axs[1]
        if "ablations" in R:
            sizes = [(10000, "propalign_n10k"), (20000, "propalign_n20k"), (40000, "propalign_base"), (80000, "propalign_n80k")]
            sizes = [(n, t) for n, t in sizes if t in R["ablations"]]
            if sizes:
                ax.plot([n for n, _ in sizes], [R["ablations"][t]["zs_bal_acc"] for _, t in sizes], "o-", color=COL["propalign"],
                        ms=3, lw=1.1, label="zero-shot bal. acc.")
                ax2 = ax.twinx()
                ax2.plot([n for n, _ in sizes], [R["ablations"][t]["concepts"]["hr"]["mae"] for _, t in sizes], "s--",
                         color=COL["regress"], ms=3, lw=1, label="HR MAE (bpm)")
                ax2.set_ylabel("HR MAE (bpm, dashed)", color=COL["regress"], fontsize=6.3, labelpad=1); ax2.spines["right"].set_visible(True)
                ax2.tick_params(axis="y", colors=COL["regress"])
                ax.set_xscale("log"); ax.set_xticks([10000, 20000, 40000, 80000]); ax.set_xticklabels(["10k", "20k", "40k", "80k"])
                ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("described training windows"); ax.set_ylabel("mean balanced acc.", color=COL["propalign"])
        ax.set_title("Scaling with described data", fontsize=7)
        ax = axs[2]
        var = [("propalign_base", "Full"), ("propalign_nocrps", "\u2212CRPS"), ("regress_base", "Regression"),
               ("propalign_coarse90", "Vague 90%"), ("regress_coarse90", "Regr. vague")]
        var = [(t, n) for t, n in var if t in A]
        y = np.arange(len(var))
        ax.barh(y + 0.2, [A[t]["zs_bal_acc"] for t, _ in var], 0.38, color=COL["propalign"], label="mean bal. acc.")
        ax.barh(y - 0.2, [A[t]["query_auroc"] for t, _ in var], 0.38, color=COL["kshot"], label="query AUROC")
        for k, (t, _) in enumerate(var):
            ax.text(1.0, k, f"ECE {A[t]['ece']:.3f}", va="center", fontsize=5.6, color="#333")
        ax.set_yticks(y); ax.set_yticklabels([n for _, n in var], fontsize=6.3); ax.invert_yaxis()
        ax.set_xlim(0.3, 1.2); ax.legend(fontsize=5.6, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.12), ncol=2)
        ax.set_title("Ablated variants (40k windows)", fontsize=7)
        save(fig, "fig_ablation")


if __name__ == "__main__":
    import json
    make(json.load(open(sys.argv[1])), sys.argv[2])
