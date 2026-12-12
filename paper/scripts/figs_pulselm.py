"""PulseLM result figures that depend only on the results JSON.
Called from analysis_pulselm.py; can be re-run alone:  python figs_pulselm.py results_pulselm.json figures"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
COL = {"chance": "#b9bec5", "majority": "#8d949c", "clip": "#e1a03c", "propalign": "#2b5c8a",
       "kshot": "#6aa2d4", "supervised": "#3d8b5d", "regress": "#c0504d"}
CAT_SHORT = {"heart_rate_category": "HR", "blood_pressure_category": "BP", "hrv_sdnn_category": "SDNN",
             "hrv_rmssd_category": "RMSSD", "hrv_pnn50_category": "pNN50", "rr_category": "RR",
             "spo2_category": "SpO$_2$", "af_label": "AF", "arrhythmia_category": "Arrhy.", "sdb_label": "SDB",
             "sqi_category": "SQI", "stress_label": "Stress"}
CATS = list(CAT_SHORT)
DS_NICE = {"afppgecg": "AF-PPG-ECG", "bcg": "BCG", "bidmc": "BIDMC", "dalia": "PPG-DaLiA", "earset": "EarSet",
           "mimicperform": "MIMIC-PERform", "ppgarrhythmia": "PPG-Arrhythmia", "ppgbp": "PPG-BP", "sdb": "SDB",
           "sensors": "Sensors", "uci": "UCI-BP", "uqvitalsigns": "UQ-VitalSigns", "utsappg": "UTSA-PPG",
           "vitaldb": "VitalDB", "wesad": "WESAD", "wildppg": "WildPPG"}
WEAR = ["dalia", "wesad", "wildppg", "earset"]


def make(R, FIG):
    def save(fig, name):
        fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(FIG, name + ".png"), dpi=400, bbox_inches="tight")
        plt.close(fig)

    PA, SUP, CL = "PropAlign (zero-shot)", "Supervised CE*", "CLIP-style (zero-shot)"

    # ---------------------------------------------------------------- Fig: label efficiency + reliability
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.75), gridspec_kw={"wspace": 0.55})
    ax = axs[0]
    key, mk = "kshot_curve_defined", "mean_defined"
    kk = sorted(R[key], key=float); mu = [np.mean(R[key][k]) for k in kk]; sd = [np.std(R[key][k]) for k in kk]
    ax.errorbar([float(k) for k in kk], mu, yerr=sd, color=COL["kshot"], marker="o", ms=3, lw=1.1, capsize=2,
                label="k-shot cut-points")
    ax.axhline(R["main"][PA][mk]["bal_acc"], color=COL["propalign"], lw=1, label="zero-shot")
    ax.axhline(R["main"][SUP][mk]["bal_acc"], color=COL["supervised"], lw=1, ls="--", label="supervised (all labels)")
    if CL in R["main"]:
        ax.axhline(R["main"][CL][mk]["bal_acc"], color=COL["clip"], lw=1, ls=":", label="CLIP-style")
    ax.set_xscale("log"); ax.set_xlabel("labels per class (k)"); ax.set_ylabel("bal. acc. (defined cats.)")
    lo = min(mu + [R["main"][PA][mk]["bal_acc"], R["main"].get(CL, R["main"][PA])[mk]["bal_acc"]]) - 0.05
    hi = max(mu + [R["main"][SUP][mk]["bal_acc"]]) + 0.04
    ax.set_ylim(lo, hi)
    ax.legend(fontsize=4.6, loc="lower right", bbox_to_anchor=(1.03, -0.02)); ax.set_title("Label efficiency", fontsize=7)
    ax = axs[1]
    cx, cy, cn = zip(*R["reliability"])
    ax.bar(cx, cy, width=0.08, color=COL["propalign"], alpha=0.8, lw=0)
    ax.plot([0, 1], [0, 1], color="#999", ls="--", lw=0.7)
    ax.set_xlabel("answer probability"); ax.set_ylabel("observed accuracy")
    ax.set_title(f"Calibration (ECE {R['answer_ece']:.3f})", fontsize=7)
    save(fig, "fig_efficiency")

    # ---------------------------------------------------------------- Fig: per-source heat map + cross-source transfer
    ps = R["per_source"][PA]
    srcs = sorted(ps, key=lambda d: DS_NICE.get(d, d).lower())
    cats = [c for c in CATS if any(c in ps[d] for d in srcs)]
    H = np.full((len(srcs), len(cats)), np.nan)
    for i, d in enumerate(srcs):
        for j, c in enumerate(cats):
            if c in ps[d]:
                H[i, j] = ps[d][c]
    has_cs = "cross_source" in R
    fig, axs = plt.subplots(1, 2 if has_cs else 1, figsize=(7.16, 2.55),
                            gridspec_kw={"width_ratios": [1.55, 1], "wspace": 0.5} if has_cs else None)
    ax = axs[0] if has_cs else axs
    im = ax.imshow(H, cmap="Blues", vmin=0.2, vmax=1.0, aspect="auto")
    for i in range(len(srcs)):
        for j in range(len(cats)):
            if not np.isnan(H[i, j]):
                ax.text(j, i, f"{H[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=5.0,
                        color="white" if H[i, j] > 0.7 else "#222")
    ax.set_xticks(range(len(cats))); ax.set_xticklabels([CAT_SHORT[c] for c in cats], fontsize=6.2, rotation=45, ha="left")
    ax.set_yticks(range(len(srcs)))
    ax.set_yticklabels([DS_NICE.get(d, d) + (" (W)" if d in WEAR else "") for d in srcs], fontsize=6.0)
    ax.tick_params(length=0); ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    cb = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.01); cb.ax.tick_params(labelsize=5.5)
    ax.set_title("PropAlign zero-shot balanced accuracy per source", fontsize=7, pad=22)
    if has_cs:
        ax = axs[1]
        CS = R["cross_source"]
        rows = [d for d in WEAR if d in CS["PropAlign (in-domain)"]["per_ds"]]
        groups = rows + ["all_wear"]
        meths = [("PropAlign (in-domain)", COL["propalign"], 1.0, "PropAlign, seen"),
                 ("PropAlign (wearables unseen)", COL["propalign"], 0.45, "PropAlign, unseen"),
                 ("Supervised CE* (in-domain)", COL["supervised"], 1.0, "Supervised$^\\dagger$, seen"),
                 ("Supervised CE* (wearables unseen)", COL["supervised"], 0.45, "Supervised$^\\dagger$, unseen")]
        meths = [m for m in meths if m[0] in CS]
        w = 0.8 / len(meths); y = np.arange(len(groups))
        for j, (m, c, al, lab) in enumerate(meths):
            vals = [(CS[m]["all_wear"] if g == "all_wear" else CS[m]["per_ds"][g])["mean"]["bal_acc"] for g in groups]
            ax.barh(y + (j - (len(meths) - 1) / 2) * w, vals, w, color=c, alpha=al, label=lab, lw=0)
        ax.set_yticks(y); ax.set_yticklabels([DS_NICE.get(g, "All wearables") for g in groups], fontsize=6.2)
        ax.invert_yaxis(); ax.set_xlim(0.2, 1.0); ax.set_xlabel("mean balanced accuracy")
        ax.legend(fontsize=5.4, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, columnspacing=0.8)
        ax.set_title("Wearables held out of training", fontsize=7, pad=24)
    save(fig, "fig_sources")

    # ---------------------------------------------------------------- Fig: ablations
    if "ablations" in R and all(t in R["ablations"] for t in ["propalign_base", "regress_base"]):
        A = R["ablations"]
        fig, axs = plt.subplots(1, 3, figsize=(7.16, 1.9), gridspec_kw={"wspace": 0.95, "width_ratios": [1, 1, 1.1]})
        ax = axs[0]
        for tags, col, lab in [([("propalign_base", 0), ("propalign_coarse50", 50), ("propalign_coarse90", 90)],
                                COL["propalign"], "PropAlign (set-censored)"),
                               ([("regress_base", 0), ("regress_coarse90", 90)], COL["regress"], "Point regression")]:
            pts = [(x, A[t]["zs_bal_acc_defined"]) for t, x in tags if t in A]
            ax.plot(*zip(*pts), "o-", color=col, label=lab, ms=3.5)
        ax.set_xlabel("% numeric HR/BP statements\nreplaced by category words")
        ax.set_ylabel("bal. acc. (defined cats.)")
        ax.legend(fontsize=5.8, loc="lower left"); ax.set_title("Robustness to vague language", fontsize=7)
        ax = axs[1]
        sizes = [(10000, "propalign_n10k"), (40000, "propalign_n40k"), (151178, "propalign_base")]
        sizes = [(n, t) for n, t in sizes if t in A]
        if sizes:
            ax.plot([n for n, _ in sizes], [A[t]["zs_bal_acc"] for _, t in sizes], "o-", color=COL["propalign"],
                    ms=3, lw=1.1)
            ax2 = ax.twinx()
            ax2.plot([n for n, _ in sizes], [A[t]["concepts"]["hr"]["mae"] for _, t in sizes], "s--",
                     color=COL["regress"], ms=3, lw=1)
            ax2.set_ylabel("HR MAE (bpm, dashed)", color=COL["regress"], fontsize=6.3, labelpad=1)
            ax2.spines["right"].set_visible(True); ax2.tick_params(axis="y", colors=COL["regress"])
            ax.set_xscale("log"); ax.set_xticks([n for n, _ in sizes])
            ax.set_xticklabels([f"{n // 1000}k" for n, _ in sizes])
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("described training windows"); ax.set_ylabel("mean bal. acc. (12 cats.)", color=COL["propalign"])
        ax.set_title("Scaling with described data", fontsize=7)
        ax = axs[2]
        var = [("propalign_base", "Full"), ("propalign_nocrps", "−CRPS"), ("regress_base", "Regression"),
               ("propalign_coarse90", "Vague 90%"), ("regress_coarse90", "Regr. vague")]
        var = [(t, n) for t, n in var if t in A]
        y = np.arange(len(var))
        ax.barh(y + 0.2, [A[t]["zs_bal_acc_defined"] for t, _ in var], 0.38, color=COL["propalign"],
                label="bal. acc. (defined)")
        ax.barh(y - 0.2, [A[t]["query_auroc"] or 0 for t, _ in var], 0.38, color=COL["kshot"], label="query AUROC")
        for k, (t, _) in enumerate(var):
            ax.text(1.0, k, f"ECE {A[t]['ece']:.3f}", va="center", fontsize=5.6, color="#333")
        ax.set_yticks(y); ax.set_yticklabels([n for _, n in var], fontsize=6.3); ax.invert_yaxis()
        ax.set_xlim(0.3, 1.2); ax.legend(fontsize=5.6, loc="upper center", bbox_to_anchor=(0.45, -0.12), ncol=2)
        ax.set_title("Ablated variants (equal budget)", fontsize=7)
        save(fig, "fig_ablation")


if __name__ == "__main__":
    import json
    make(json.load(open(sys.argv[1])), sys.argv[2])
