"""All numbers and result figures used in the paper.

usage: python analysis.py <data_dir> <runs_dir> <fig_dir> <out_json> [--skip_ablations]
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, "/home/user/pulselm/propalign")
from core import (QA_CATS, SCHEMA, PropAlignModel, RegressModel, REG_KEYS, build_targets, load_split,  # noqa
                  parse_qa, predict_posteriors, preprocess)
from evaluate import (ORD_OPTIONS, ORDINAL, calibrate_cuts, cdf_scores, conformal_interval, posterior_median,  # noqa
                      stated_values)
from proplang import ATTR_NAMES, BP, CAT_ATTRS, NUM_ATTRS, bp_stage_masks, compile_category, compile_query  # noqa

torch.set_num_threads(4)
DATA, RUNS, FIG, OUTJ = sys.argv[1:5]
SKIP_ABL = "--skip_ablations" in sys.argv
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "legend.frameon": False})
COL = {"chance": "#b9bec5", "majority": "#8d949c", "clip": "#e1a03c", "propalign": "#2b5c8a",
       "kshot": "#6aa2d4", "supervised": "#3d8b5d", "regress": "#c0504d"}
CAT_SHORT = {"heart_rate_category": "HR", "blood_pressure_category": "BP stage", "hrv_sdnn_category": "SDNN",
             "hrv_rmssd_category": "RMSSD", "spo2_category": "SpO$_2$"}
CATS = list(CAT_SHORT)
R = {}

te, va = load_split(DATA, "test"), load_split(DATA, "validation")
Xte, Xva = preprocess(te["signal"]), preprocess(va["signal"])
subj = te["subject"]
items = [(i, c, a) for i, q in enumerate(te["qa"]) for c, a in parse_qa(q).items()]
vitems = [(i, c, a) for i, q in enumerate(va["qa"]) for c, a in parse_qa(q).items()]
tm, tp = build_targets(te["text"])
vm, vp = build_targets(va["text"])


# ------------------------------------------------------------------ helpers
def bal_acc(y, p, labels):
    y, p = np.asarray(y), np.asarray(p)
    rec = [np.mean(p[y == l] == l) for l in labels if (y == l).any()]
    return float(np.mean(rec))


def summarize(preds):
    out = {}
    for c in CATS:
        idx = [k for k, (_, cc, _) in enumerate(items) if cc == c]
        y = [items[k][2] for k in idx]; p = [preds[k] for k in idx]
        out[c] = {"bal_acc": bal_acc(y, p, SCHEMA[c]["answers"]), "acc": float(np.mean(np.array(y) == np.array(p))),
                  "n": len(idx)}
    out["mean"] = {k: float(np.mean([out[c][k] for c in CATS])) for k in ["bal_acc", "acc"]}
    return out


ITEM_SUBJ = np.array([subj[i] for i, _, _ in items])
ITEM_CAT = np.array([c for _, c, _ in items])
ITEM_Y = np.array([a for _, _, a in items])
U_SUBJ = np.unique(ITEM_SUBJ)


def bootstrap_mean_balacc(preds, reps=500, seed=0):
    """Subject-level cluster bootstrap of the mean (over categories) balanced accuracy."""
    rng = np.random.default_rng(seed)
    P = np.asarray(preds)
    by_s = {s: np.where(ITEM_SUBJ == s)[0] for s in U_SUBJ}
    vals = []
    for _ in range(reps):
        idx = np.concatenate([by_s[s] for s in rng.choice(U_SUBJ, len(U_SUBJ), replace=True)])
        y, p, c = ITEM_Y[idx], P[idx], ITEM_CAT[idx]
        vals.append(np.mean([bal_acc(y[c == k], p[c == k], SCHEMA[k]["answers"]) for k in CATS]))
    # Resamples that miss a rare class (e.g. SpO2 'low') average fewer recalls, which skews the
    # percentile interval; we therefore report point +/- 1.96 x bootstrap standard error.
    pt = np.mean([bal_acc(ITEM_Y[ITEM_CAT == k], P[ITEM_CAT == k], SCHEMA[k]["answers"]) for k in CATS])
    se = float(np.std(vals, ddof=1))
    return [float(pt - 1.96 * se), float(pt + 1.96 * se)]


def answers(post, hrv_cuts=None, factorized_bp=False):
    preds, probs = [], []
    for i, c, a in items:
        attr, masks, _ = compile_category(c, hrv_cuts)
        p = post[attr][i]
        if factorized_bp and attr == "bp":
            pp = p.reshape(BP.a.n, BP.b.n)
            p = np.outer(pp.sum(1), pp.sum(0)).reshape(-1)
        pr = {o: float((p * m).sum()) for o, m in masks.items()}
        preds.append(max(pr, key=pr.get)); probs.append(pr)
    return preds, probs


def regress_posteriors(model, X, sig):
    """Turn point predictions into discretised Gaussians (sigma from validation residuals)."""
    model.eval()
    outs = {k: [] for k in REG_KEYS}; cats = {a: [] for a in CAT_ATTRS}
    with torch.no_grad():
        for i in range(0, len(X), 512):
            o = model(torch.from_numpy(X[i:i + 512]))
            for k in REG_KEYS:
                outs[k].append(o[k].numpy())
            for a in CAT_ATTRS:
                cats[a].append(o[a].softmax(-1).numpy())
    mu = {k: np.concatenate(v) for k, v in outs.items()}
    post = {a: np.concatenate(v) for a, v in cats.items()}

    def disc(m, s, A, log=False):
        c = np.log(np.maximum(A.centers, 1.0)) if log else A.centers
        p = np.exp(-0.5 * ((c[None] - m[:, None]) / s) ** 2) + 1e-12
        return p / p.sum(1, keepdims=True)
    for k in ["hr", "sdnn", "rmssd", "pnn50", "resp", "spo2", "age", "bmi"]:
        post[k] = disc(mu[k], sig[k], NUM_ATTRS[k], log=k in ("sdnn", "rmssd"))
    ps, pd = disc(mu["sbp"], sig["sbp"], BP.a), disc(mu["dbp"], sig["dbp"], BP.b)
    post["bp"] = (ps[:, :, None] * pd[:, None, :]).reshape(len(X), -1)
    return post, mu


def regress_sigma(model):
    _, mu = regress_posteriors(model, Xva, {k: 1.0 for k in REG_KEYS})
    from core import regression_targets
    t, ok = regression_targets(vm, vp)
    return {k: float(np.std((mu[k] - t[k])[ok[k]])) if ok[k].sum() > 10 else 1.0 for k in REG_KEYS}


def concept_metrics(post, vpost):
    out = {}
    for a in ["hr", "sdnn", "rmssd", "age", "bmi", "spo2"]:
        v, ok = stated_values(tm, tp, a); vv, vok = stated_values(vm, vp, a)
        med = posterior_median(post, a)
        s_val = cdf_scores(vpost, a, vv)[vok]; n = len(s_val)
        q = np.quantile(s_val, min(1.0, np.ceil((n + 1) * 0.9) / n), method="higher")
        lo, hi = conformal_interval(post, a, q)
        out[a] = {"mae": float(np.abs(med - v)[ok].mean()), "cov90": float(((v >= lo) & (v <= hi))[ok].mean()),
                  "width90": float((hi - lo)[ok].mean()), "n": int(ok.sum())}
    okb = tp["bp"] & (tm["bp"].sum(1) <= 4)
    ms = tm["bp"].reshape(-1, BP.a.n, BP.b.n)
    sv = (ms.any(2) * BP.a.centers).sum(1) / np.maximum(ms.any(2).sum(1), 1)
    dv = (ms.any(1) * BP.b.centers).sum(1) / np.maximum(ms.any(1).sum(1), 1)
    p = post["bp"].reshape(-1, BP.a.n, BP.b.n)
    for nm, marg, A, v in [("sbp", p.sum(2), BP.a, sv), ("dbp", p.sum(1), BP.b, dv)]:
        med = A.centers[np.minimum((marg.cumsum(1) < 0.5).sum(1), A.n - 1)]
        out[nm] = {"mae": float(np.abs(med - v)[okb].mean()), "n": int(okb.sum())}
    return out


QUERIES = {"HR > 90 and SDNN < 30": ("hr", "sdnn"), "HR < 70 and RMSSD > 40": ("hr", "rmssd"),
           "SBP >= 130 and HR > 80": ("bp", "hr")}


def query_eval(post):
    out = {}
    for q, need in QUERIES.items():
        ok = np.ones(len(Xte), bool)
        for a in need:
            ok &= tp[a] & (tm[a].sum(1) <= (4 if a == "bp" else 2))
        score, truth = np.ones(len(Xte)), np.ones(len(Xte), bool)
        for a, m in compile_query(q):
            score *= (post[a] * m).sum(1); truth &= (tm[a] & m).any(1)
        out[q] = {"ok": ok, "score": score, "truth": truth, "auroc": float(roc_auc_score(truth[ok], score[ok])),
                  "n": int(ok.sum()), "pos": float(truth[ok].mean())}
    return out


def load_pa(path):
    m = PropAlignModel(); m.load_state_dict(torch.load(path)); m.eval(); return m


# ================================================================== main models
print("main models ...", flush=True)
pa = load_pa(os.path.join(RUNS, "propalign.pt"))
post, vpost = predict_posteriors(pa, Xte), predict_posteriors(pa, Xva)
pa_pred, pa_prob = answers(post)
M = {"PropAlign (zero-shot)": pa_pred}

# chance / majority
rng = np.random.default_rng(0)
M["Chance"] = [SCHEMA[c]["answers"][rng.integers(len(SCHEMA[c]["answers"]))] for _, c, _ in items]
tr_qa = [parse_qa(q) for q in load_split(DATA, "train")["qa"]]
prior = {c: max(SCHEMA[c]["answers"], key=lambda o: sum(q.get(c) == o for q in tr_qa)) for c in CATS}
M["Majority*"] = [prior[c] for _, c, _ in items]

# CLIP
from sentence_transformers import SentenceTransformer  # noqa: E402
from train import ClipModel, SupModel  # noqa: E402
st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
cm = ClipModel(384); cm.load_state_dict(torch.load(os.path.join(RUNS, "clip.pt"))); cm.eval()
with torch.no_grad():
    zp = torch.cat([cm.embed_ppg(torch.from_numpy(Xte[i:i + 512])) for i in range(0, len(Xte), 512)])


def clip_preds(with_defs=True):
    proto = {}
    for c in CATS:
        defs = compile_category(c)[2]
        nice = c.replace("_", " ").replace("category", "").strip()
        for o in SCHEMA[c]["answers"]:
            on = o.replace("_", " ")
            prompts = [f"{nice}: {on}.", f"The PPG shows {on} ({nice})."]
            if with_defs:
                prompts.append(f"{nice} is {on}, i.e. {defs.get(o, on)}.")
            with torch.no_grad():
                e = cm.embed_text(torch.from_numpy(st.encode(prompts, normalize_embeddings=True))).mean(0)
            proto[(c, o)] = torch.nn.functional.normalize(e, dim=0)
    out = []
    for i, c, a in items:
        sims = {o: float(zp[i] @ proto[(c, o)]) for o in SCHEMA[c]["answers"]}
        out.append(max(sims, key=sims.get))
    return out


M["CLIP-style (zero-shot)"] = clip_preds(True)
R["clip_no_definitions"] = summarize(clip_preds(False))["mean"]

sm = SupModel(); sm.load_state_dict(torch.load(os.path.join(RUNS, "supervised.pt"))); sm.eval()
with torch.no_grad():
    outs = [sm(torch.from_numpy(Xte[i:i + 512])) for i in range(0, len(Xte), 512)]
lg = {c: torch.cat([o[c] for o in outs]).numpy() for c in QA_CATS}
M["Supervised CE*"] = [SCHEMA[c]["answers"][lg[c][i].argmax()] for i, c, _ in items]

# k-shot cut-points (several seeds), keeps zero-shot answers for non-ordinal categories
med_te = {a: posterior_median(post, a) for a in set(ORDINAL.values())}
med_va = {a: posterior_median(vpost, a) for a in set(ORDINAL.values())}


def kshot_preds(k, seed):
    r = np.random.default_rng(seed)
    cal = {}
    for c, attr in ORDINAL.items():
        vy = [(i, a) for i, cc, a in vitems if cc == c]
        if not vy:
            continue
        vi, vl = zip(*vy)
        cal[c] = calibrate_cuts(med_va[attr][list(vi)], vl, ORD_OPTIONS[c], k, r)
    return [str(cal[c](med_te[ORDINAL[c]][i:i + 1])[0]) if c in cal else pa_pred[n]
            for n, (i, c, a) in enumerate(items)]


M["PropAlign (10-shot cut-points)*"] = kshot_preds(10, 0)
R["main"] = {m: summarize(p) for m, p in M.items()}
print("bootstrap ...", flush=True)
R["main_ci"] = {m: bootstrap_mean_balacc(p) for m, p in M.items()}
R["bp_factorized"] = summarize(answers(post, factorized_bp=True)[0])["blood_pressure_category"]
R["bp_joint"] = R["main"]["PropAlign (zero-shot)"]["blood_pressure_category"]

# k-shot curve
ks = [1, 2, 5, 10, 25, 50, 100]
R["kshot_curve"] = {k: [summarize(kshot_preds(k, s))["mean"]["bal_acc"] for s in range(5)] for k in ks}

# concepts + conformal
R["concepts"] = concept_metrics(post, vpost)
cov_curve = {}
for a in ["hr", "sdnn", "rmssd", "age"]:
    v, ok = stated_values(tm, tp, a); vv, vok = stated_values(vm, vp, a)
    s_val = cdf_scores(vpost, a, vv)[vok]; n = len(s_val); row = []
    for alpha in [0.5, 0.4, 0.3, 0.2, 0.1, 0.05]:
        q = np.quantile(s_val, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
        lo, hi = conformal_interval(post, a, q)
        row.append((1 - alpha, float(((v >= lo) & (v <= hi))[ok].mean())))
    cov_curve[a] = row
R["coverage_curve"] = cov_curve

# compositional
Q = query_eval(post)
clipq = {}
for q in QUERIES:
    nl = q.replace("HR", "heart rate").replace(">=", "at least").replace(">", "above").replace("<", "below")
    with torch.no_grad():
        e = cm.embed_text(torch.from_numpy(st.encode([nl], normalize_embeddings=True)))[0]
    clipq[q] = (zp @ e).numpy()
R["compositional"] = {q: {"propalign": Q[q]["auroc"], "clip": float(roc_auc_score(Q[q]["truth"][Q[q]["ok"]],
                                                                                   clipq[q][Q[q]["ok"]])),
                          "n": Q[q]["n"], "pos": Q[q]["pos"]} for q in QUERIES}

# answer calibration (ECE of the zero-shot answer probability)
conf = np.array([max(p.values()) for p in pa_prob]); corr = np.array(pa_pred) == ITEM_Y
bins = np.linspace(0, 1, 11); ece = 0.0; rel = []
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (conf > lo) & (conf <= hi)
    if m.any():
        ece += m.mean() * abs(conf[m].mean() - corr[m].mean()); rel.append((float(conf[m].mean()), float(corr[m].mean()), int(m.sum())))
R["answer_ece"] = float(ece); R["reliability"] = rel

# ------------------------------------------------------------------ deletion test (faithfulness)
# Saliency = |grad x input| of the attribute's posterior mean. We zero the top-q% salient samples
# (or the same number of random samples) and measure the relative change of the model's own estimate.
print("deletion test ...", flush=True)
okd = np.where(tp["sdnn"])[0][:400]
Xd = Xte[okd]


def expect(o, a):
    if a == "sbp":
        return (o["bp"].softmax(-1) * torch.tensor(BP.grid()[0], dtype=torch.float32)).sum(-1)
    return (o[a].softmax(-1) * torch.tensor(NUM_ATTRS[a].centers, dtype=torch.float32)).sum(-1)


def pred_e(Xa, a):
    with torch.no_grad():
        return np.concatenate([expect(pa(torch.from_numpy(Xa[i:i + 200])), a).numpy() for i in range(0, len(Xa), 200)])


del_curve = {"frac": [0.0, 0.025, 0.05, 0.1, 0.2, 0.3]}
rng = np.random.default_rng(0)
for a in ["hr", "sdnn", "sbp"]:
    x0 = torch.from_numpy(Xd).requires_grad_(True)
    expect(pa(x0), a).sum().backward()
    sal = (x0.grad * x0).abs().sum(1).detach().numpy()
    sal = np.apply_along_axis(lambda g: np.convolve(g, np.ones(25) / 25, "same"), 1, sal)
    base = pred_e(Xd, a)
    for kind in ["saliency", "random"]:
        row = []
        for frac in del_curve["frac"]:
            k = int(frac * Xd.shape[-1]); mk = np.zeros_like(sal, bool)
            if k and kind == "saliency":
                np.put_along_axis(mk, np.argsort(-sal, 1)[:, :k], True, 1)
            elif k:
                for r_ in range(len(mk)):
                    mk[r_, rng.choice(sal.shape[1], k, replace=False)] = True
            Xp = Xd.copy(); Xp[:, 0][mk] = 0; Xp[:, 1][mk] = 0
            row.append(float(np.abs(pred_e(Xp, a) - base).mean() / np.abs(base).mean() * 100))
        del_curve[f"{a}_{kind}"] = row
R["deletion"] = del_curve

def ece_of(probs, preds):
    cf = np.array([max(p.values()) for p in probs]); cr = np.array(preds) == ITEM_Y; e = 0.0
    for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        m = (cf > lo) & (cf <= hi)
        if m.any():
            e += m.mean() * abs(cf[m].mean() - cr[m].mean())
    return float(e)


# ================================================================== ablations
ABL = os.path.join(RUNS, "ablations")
if not SKIP_ABL and os.path.isdir(ABL):
    print("ablations ...", flush=True)
    A = {}
    for tag, kind in [("propalign_base", "pa"), ("propalign_nocrps", "pa"), ("regress_base", "rg"),
                      ("propalign_coarse50", "pa"), ("propalign_coarse90", "pa"), ("regress_coarse90", "rg"),
                      ("propalign_n10k", "pa"), ("propalign_n20k", "pa"), ("propalign_n80k", "pa")]:
        f = os.path.join(ABL, tag + ".pt")
        if not os.path.exists(f):
            continue
        if kind == "pa":
            m = load_pa(f); p_, vp_ = predict_posteriors(m, Xte), predict_posteriors(m, Xva)
        else:
            m = RegressModel(); m.load_state_dict(torch.load(f)); sig = regress_sigma(m)
            p_, _ = regress_posteriors(m, Xte, sig); vp_, _ = regress_posteriors(m, Xva, sig)
        pr_, pb_ = answers(p_); s = summarize(pr_); c = concept_metrics(p_, vp_); q = query_eval(p_)
        A[tag] = {"zs_bal_acc": s["mean"]["bal_acc"], "per_cat": {k: s[k]["bal_acc"] for k in CATS},
                  "concepts": c, "query_auroc": float(np.mean([q[k]["auroc"] for k in q])),
                  "ece": ece_of(pb_, pr_)}
        print(tag, A[tag]["zs_bal_acc"], flush=True)
    R["ablations"] = A


# ================================================================== figures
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
ax.legend(ncol=2, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, 1.34), frameon=False, columnspacing=0.8,
          handlelength=1.2)
save(fig, "fig_zeroshot")

# Fig: concepts (3 hexbins + coverage curve)
fig, axs = plt.subplots(1, 4, figsize=(7.16, 1.9), gridspec_kw={"wspace": 0.45})
for ax, (a, lim, logs) in zip(axs[:3], [("hr", (35, 140), False), ("sbp", (60, 200), False), ("sdnn", (2, 150), True)]):
    if a == "sbp":
        okb = tp["bp"] & (tm["bp"].sum(1) <= 4)
        ms = tm["bp"].reshape(-1, BP.a.n, BP.b.n)
        v = (ms.any(2) * BP.a.centers).sum(1) / np.maximum(ms.any(2).sum(1), 1)
        p = post["bp"].reshape(-1, BP.a.n, BP.b.n).sum(2)
        med = BP.a.centers[np.minimum((p.cumsum(1) < 0.5).sum(1), BP.a.n - 1)]; ok = okb
        lab = "SBP (mmHg)"
    else:
        v, ok = stated_values(tm, tp, a); med = posterior_median(post, a)
        lab = {"hr": "HR (bpm)", "sdnn": "SDNN (ms)"}[a]
    jit = np.random.default_rng(0).normal(0, 0.6 if not logs else 0.02, ok.sum())
    xv, yv = v[ok], med[ok] * (np.exp(jit) if logs else 1) + (0 if logs else jit)
    ax.hexbin(xv, yv, gridsize=35, cmap="Blues", mincnt=1, bins="log", xscale="log" if logs else "linear",
              yscale="log" if logs else "linear", extent=None)
    ax.plot(lim, lim, color="#d1603d", lw=0.8, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("stated " + lab, fontsize=6.8); ax.set_ylabel("posterior median", fontsize=6.8)
    ax.set_title(f"MAE {R['concepts'][a]['mae']:.1f}", fontsize=7)
ax = axs[3]
for a, c in zip(["hr", "sdnn", "rmssd", "age"], ["#2b5c8a", "#d1603d", "#e1a03c", "#3d8b5d"]):
    nom, emp = zip(*R["coverage_curve"][a]); ax.plot(nom, emp, "o-", ms=2.5, lw=1, color=c, label=a.upper())
ax.plot([0.45, 1], [0.45, 1], color="#999", lw=0.7, ls="--")
ax.set_xlabel("nominal coverage", fontsize=6.8); ax.set_ylabel("empirical coverage", fontsize=6.8)
ax.legend(fontsize=5.8, loc="lower right"); ax.set_title("Conformal intervals", fontsize=7)
save(fig, "fig_concepts")

# Fig: label efficiency + data scaling + reliability
fig, axs = plt.subplots(1, 3, figsize=(7.16, 1.95), gridspec_kw={"wspace": 0.4})
ax = axs[0]
kk = list(R["kshot_curve"]); mu = [np.mean(R["kshot_curve"][k]) for k in kk]; sd = [np.std(R["kshot_curve"][k]) for k in kk]
ax.errorbar(kk, mu, yerr=sd, color=COL["kshot"], marker="o", ms=3, lw=1.1, capsize=2, label="PropAlign + k-shot cut-points")
ax.axhline(R["main"]["PropAlign (zero-shot)"]["mean"]["bal_acc"], color=COL["propalign"], lw=1, label="PropAlign zero-shot")
ax.axhline(R["main"]["Supervised CE*"]["mean"]["bal_acc"], color=COL["supervised"], lw=1, ls="--", label="Supervised (80k labels)")
ax.axhline(R["main"]["CLIP-style (zero-shot)"]["mean"]["bal_acc"], color=COL["clip"], lw=1, ls=":", label="CLIP-style zero-shot")
ax.set_xscale("log"); ax.set_xlabel("labelled examples per class (k)"); ax.set_ylabel("mean balanced acc.")
ax.legend(fontsize=5.4, loc="lower right"); ax.set_title("Label efficiency", fontsize=7)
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
        ax2.set_ylabel("HR MAE (bpm)", color=COL["regress"], fontsize=6.8); ax2.spines["right"].set_visible(True)
        ax2.tick_params(axis="y", colors=COL["regress"])
        ax.set_xscale("log"); ax.set_xticks([10000, 20000, 40000, 80000]); ax.set_xticklabels(["10k", "20k", "40k", "80k"])
ax.set_xlabel("described training windows"); ax.set_ylabel("mean balanced acc.", color=COL["propalign"])
ax.set_title("Scaling with paired text", fontsize=7)
ax = axs[2]
cx, cy, cn = zip(*R["reliability"])
ax.bar(cx, cy, width=0.08, color=COL["propalign"], alpha=0.8, lw=0)
ax.plot([0, 1], [0, 1], color="#999", ls="--", lw=0.7)
ax.set_xlabel("answer probability"); ax.set_ylabel("observed accuracy")
ax.set_title(f"Answer calibration (ECE {R['answer_ece']:.3f})", fontsize=7)
save(fig, "fig_efficiency")

# Fig: compositional ROC + deletion
fig, axs = plt.subplots(1, 4, figsize=(7.16, 1.85), gridspec_kw={"wspace": 0.42})
for ax, q in zip(axs[:3], QUERIES):
    ok, tr_ = Q[q]["ok"], Q[q]["truth"]
    for sc, c, nm in [(Q[q]["score"], COL["propalign"], "PropAlign"), (clipq[q], COL["clip"], "CLIP-style")]:
        f_, t_, _ = roc_curve(tr_[ok], sc[ok])
        ax.plot(f_, t_, color=c, lw=1.2, label=f"{nm} {roc_auc_score(tr_[ok], sc[ok]):.3f}")
    ax.plot([0, 1], [0, 1], color="#bbb", lw=0.6, ls="--")
    ax.set_title(q.replace(">=", "≥").replace(" and ", " ∧ "), fontsize=6.6)
    ax.set_xlabel("FPR", fontsize=6.8); ax.set_ylabel("TPR", fontsize=6.8); ax.legend(fontsize=5.6, loc="lower right")
ax = axs[3]
fr = np.array(del_curve["frac"]) * 100
for a_, c_ in [("sdnn", "#d1603d"), ("sbp", "#2b5c8a"), ("hr", "#3d8b5d")]:
    ax.plot(fr, del_curve[f"{a_}_saliency"], "o-", color=c_, ms=2.5, lw=1.1, label=a_.upper())
    ax.plot(fr, del_curve[f"{a_}_random"], ":", color=c_, lw=1)
ax.set_xlabel("% samples zeroed (solid: salient, dotted: random)", fontsize=5.8)
ax.set_ylabel("change of estimate (%)", fontsize=6.8); ax.legend(fontsize=5.6); ax.set_title("Saliency faithfulness", fontsize=7)
save(fig, "fig_queries")

# Fig: two explanation examples
fig, axs = plt.subplots(2, 2, figsize=(7.16, 2.6), gridspec_kw={"width_ratios": [2.1, 1], "hspace": 0.75, "wspace": 0.18})
ex_items = []
for c, want, pmin in [("hrv_sdnn_category", "low", 0.9), ("blood_pressure_category", None, 0.4)]:
    cand = [(n, i, cc, a) for n, (i, cc, a) in enumerate(items)
            if cc == c and pa_pred[n] == a and (a == want if want else a != "normal")]
    cand = [x for x in cand if max(pa_prob[x[0]].values()) > pmin] or cand
    if cand:
        ex_items.append(cand[0])
for row, (n, i, c, a) in enumerate(ex_items[:2]):
    attr = compile_category(c)[0]
    x = torch.from_numpy(Xte[i:i + 1]).requires_grad_(True)
    pr = pa(x)[attr].softmax(-1)[0]
    tgt = (pr * torch.tensor(NUM_ATTRS[attr].centers if attr in NUM_ATTRS else BP.grid()[0], dtype=torch.float32)).sum()
    tgt.backward()
    g = (x.grad[0] * x[0]).abs().sum(0).detach().numpy(); g = np.convolve(g, np.ones(25) / 25, "same")
    t = np.arange(1250) / 125
    ax = axs[row, 0]
    ax.plot(t, Xte[i, 0], color="#2b5c8a", lw=0.8)
    ax.fill_between(t, Xte[i, 0].min(), Xte[i, 0].max(), where=g > np.quantile(g, 0.85), color="#d1603d", alpha=0.25, lw=0)
    ax.set_yticks([]); ax.set_xlabel("time (s)", fontsize=6.8)
    pp = pa_prob[n]
    ax.set_title(f"{CAT_SHORT[c]}: answer '{max(pp, key=pp.get)}' (P={max(pp.values()):.2f}); ground truth '{a}'",
                 fontsize=7, loc="left")
    ax = axs[row, 1]
    p = post[attr][i]
    if attr in NUM_ATTRS:
        Aa = NUM_ATTRS[attr]; _, masks, _ = compile_category(c)
        for (o, mk), col in zip(masks.items(), ["#d1603d", "#3d8b5d", "#e1a03c"]):
            ax.bar(Aa.centers[mk], p[mk], width=np.diff(Aa.edges)[mk], color=col, label=o, lw=0)
        ax.set_xscale("log"); ax.set_xlabel(f"{attr.upper()} (ms)", fontsize=6.8); ax.legend(fontsize=5.5)
    else:
        st_ = bp_stage_masks(); reg = np.zeros(BP.n)
        for k_, nm in enumerate(["normal", "elevated", "hypertension_stage1", "hypertension_stage2", "hypertensive_crisis"]):
            reg[st_[nm]] = k_
        cmp = matplotlib.colors.ListedColormap(["#d9f0d3", "#fee8a8", "#fdc086", "#f4a582", "#d6604d"])
        ax.imshow(reg.reshape(BP.a.n, BP.b.n).T, origin="lower", aspect="auto", cmap=cmp, alpha=0.8,
                  extent=[BP.a.edges[0], BP.a.edges[-1], BP.b.edges[0], BP.b.edges[-1]])
        pb = p.reshape(BP.a.n, BP.b.n)
        ax.contour(BP.a.centers, BP.b.centers, pb.T, levels=np.quantile(pb[pb > 0], [0.8, 0.95, 0.99]),
                   colors=["#2b5c8a"], linewidths=0.7)
        ax.set_xlim(70, 200); ax.set_ylim(30, 125); ax.set_xlabel("SBP (mmHg)", fontsize=6.8); ax.set_ylabel("DBP", fontsize=6.8)
    ax.set_title("attribute posterior", fontsize=7)
save(fig, "fig_explain")

# Fig: ablations -- (a) robustness to vague text, (b) per-variant answer quality vs calibration
if "ablations" in R and all(t in R["ablations"] for t in ["propalign_base", "regress_base"]):
    A = R["ablations"]
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 1.9), gridspec_kw={"wspace": 0.42, "width_ratios": [1, 1, 1.25]})
    ax = axs[0]
    for kind, tags, col, lab in [("pa", [("propalign_base", 0), ("propalign_coarse50", 50), ("propalign_coarse90", 90)],
                                  COL["propalign"], "PropAlign (set-censored)"),
                                 ("rg", [("regress_base", 0), ("regress_coarse90", 90)], COL["regress"],
                                  "Point regression")]:
        pts = [(x, A[t]["zs_bal_acc"]) for t, x in tags if t in A]
        ax.plot(*zip(*pts), "o-", color=col, label=lab, ms=3.5)
    ax.set_xlabel("% numeric HR/BP statements\nreplaced by category words"); ax.set_ylabel("zero-shot mean bal. acc.")
    ax.legend(fontsize=5.8, frameon=False); ax.set_title("Robustness to vague language", fontsize=7)
    ax = axs[1]
    pts = [(x, A[t]["concepts"]["hr"]["mae"], A[t]["concepts"]["sbp"]["mae"]) for t, x in
           [("propalign_base", 0), ("propalign_coarse50", 50), ("propalign_coarse90", 90)] if t in A]
    rpts = [(x, A[t]["concepts"]["hr"]["mae"]) for t, x in [("regress_base", 0), ("regress_coarse90", 90)] if t in A]
    ax.plot([p_[0] for p_ in pts], [p_[1] for p_ in pts], "o-", color=COL["propalign"], ms=3.5, label="PropAlign HR")
    ax.plot([p_[0] for p_ in rpts], [p_[1] for p_ in rpts], "o-", color=COL["regress"], ms=3.5, label="Regression HR")
    ax.set_xlabel("% statements made vague"); ax.set_ylabel("HR MAE (bpm)"); ax.legend(fontsize=5.8, frameon=False)
    ax.set_title("Concept accuracy under vague text", fontsize=7)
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
    ax.set_xlim(0.3, 1.18); ax.legend(fontsize=5.6, frameon=False, loc="lower right", bbox_to_anchor=(1.02, -0.02))
    ax.set_title("Ablated variants (40k windows)", fontsize=7)
    save(fig, "fig_ablation")

R["examples"] = [{"item": int(n), "window": int(i), "category": c, "truth": a, "probs": pa_prob[n],
                  "text": str(te["text"][i])} for n, i, c, a in ex_items[:2]]
json.dump(R, open(OUTJ, "w"), indent=1, default=float)
print(json.dumps({k: R[k] for k in ["main_ci", "bp_factorized", "bp_joint", "clip_no_definitions", "answer_ece",
                                    "compositional", "deletion"]}, indent=1, default=float))
for m in R["main"]:
    print(m, {k: round(v["bal_acc"], 3) for k, v in R["main"][m].items()})
