"""All PulseLM numbers and result figures used in the paper.

usage: python analysis_pulselm.py <data_dir> <runs_dir> <fig_dir> <out_json> [--skip_ablations] [--fast]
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
from proplang import BP, CAT_ATTRS, NUM_ATTRS, bp_stage_masks, compile_category, compile_query  # noqa

torch.set_num_threads(int(os.environ.get("THREADS", 4)))
DATA, RUNS, FIG, OUTJ = sys.argv[1:5]
SKIP_ABL = "--skip_ablations" in sys.argv
FAST = "--fast" in sys.argv
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "legend.frameon": False})
COL = {"chance": "#b9bec5", "majority": "#8d949c", "clip": "#e1a03c", "propalign": "#2b5c8a",
       "kshot": "#6aa2d4", "supervised": "#3d8b5d", "regress": "#c0504d"}
CAT_SHORT = {"heart_rate_category": "HR", "blood_pressure_category": "BP", "hrv_sdnn_category": "SDNN",
             "hrv_rmssd_category": "RMSSD", "hrv_pnn50_category": "pNN50", "rr_category": "RR",
             "spo2_category": "SpO$_2$", "af_label": "AF", "arrhythmia_category": "Arrhy.", "sdb_label": "SDB",
             "sqi_category": "SQI", "stress_label": "Stress"}
DEFINED = ["heart_rate_category", "blood_pressure_category", "hrv_sdnn_category", "hrv_rmssd_category",
           "hrv_pnn50_category", "rr_category", "spo2_category"]          # answer = region of a numeric attribute
NAMED = ["af_label", "arrhythmia_category", "sdb_label", "sqi_category", "stress_label"]  # answer = a named class
CATS = DEFINED + NAMED
WEAR = ["dalia", "wesad", "wildppg", "earset"]
# Convention implied by PulseLM's own text/label pairs (estimated on the *validation* split; see text).
BENCH_CUTS = {"sdnn": (50.0, 100.0), "rmssd": (20.0, 50.0), "pnn50": (5.0, 25.0)}
R = {}

te, va = load_split(DATA, "test"), load_split(DATA, "validation")
Xte, Xva = preprocess(te["signal"]), preprocess(va["signal"])
subj, dsn = te["subject"], te["dataset"]
items = [(i, c, a) for i, q in enumerate(te["qa"]) for c, a in parse_qa(q).items() if c in CATS]
vitems = [(i, c, a) for i, q in enumerate(va["qa"]) for c, a in parse_qa(q).items() if c in CATS]
tm, tp = build_targets(te["text"])
vm, vp = build_targets(va["text"])
ITEM_I = np.array([i for i, _, _ in items])
ITEM_CAT = np.array([c for _, c, _ in items])
ITEM_Y = np.array([a for _, _, a in items], dtype=object)
ITEM_SUBJ = subj[ITEM_I]
ITEM_DS = dsn[ITEM_I]
CAT_IDX = {c: np.where(ITEM_CAT == c)[0] for c in CATS}
U_SUBJ = np.unique(ITEM_SUBJ)
R["n_items"] = {c: int(len(CAT_IDX[c])) for c in CATS}
R["n_windows_test"] = int(len(Xte))
R["n_subjects_test"] = int(len(np.unique(subj)))
R["sources_per_cat"] = {c: sorted(set(ITEM_DS[CAT_IDX[c]])) for c in CATS}
print({CAT_SHORT[c]: R["n_items"][c] for c in CATS}, flush=True)


# ------------------------------------------------------------------ helpers
def bal_acc(y, p, labels=None):
    y, p = np.asarray(y), np.asarray(p)
    rec = [np.mean(p[y == l] == l) for l in np.unique(y)]
    return float(np.mean(rec)) if rec else float("nan")


def summarize(preds, idx_mask=None):
    P = np.asarray(preds, dtype=object)
    out = {}
    for c in CATS:
        idx = CAT_IDX[c] if idx_mask is None else CAT_IDX[c][idx_mask[CAT_IDX[c]]]
        if len(idx) == 0:
            continue
        out[c] = {"bal_acc": bal_acc(ITEM_Y[idx], P[idx]), "acc": float(np.mean(ITEM_Y[idx] == P[idx])),
                  "n": int(len(idx))}
    for grp, cs in [("mean", CATS), ("mean_defined", DEFINED), ("mean_named", NAMED)]:
        cs = [c for c in cs if c in out]
        if cs:
            out[grp] = {k: float(np.mean([out[c][k] for c in cs])) for k in ["bal_acc", "acc"]}
    return out


BY_S = {s: np.where(ITEM_SUBJ == s)[0] for s in U_SUBJ}


def bootstrap(preds, reps=300, seed=0, cats=CATS):
    """Subject-level cluster bootstrap of the mean (over categories) balanced accuracy: point +/- 1.96 SE."""
    rng = np.random.default_rng(seed)
    P = np.asarray(preds, dtype=object)
    vals = []
    for _ in range(reps):
        idx = np.concatenate([BY_S[s] for s in rng.choice(U_SUBJ, len(U_SUBJ), replace=True)])
        y, p, c = ITEM_Y[idx], P[idx], ITEM_CAT[idx]
        vals.append(np.nanmean([bal_acc(y[c == k], p[c == k]) if (c == k).any() else np.nan for k in cats]))
    pt = np.mean([bal_acc(ITEM_Y[CAT_IDX[k]], P[CAT_IDX[k]]) for k in cats])
    se = float(np.std(vals, ddof=1))
    return [float(pt - 1.96 * se), float(pt + 1.96 * se)]


def answers(post, hrv_cuts=None, factorized_bp=False):
    preds = np.empty(len(items), dtype=object); conf = np.zeros(len(items))
    probs = [None] * len(items)
    for c in CATS:
        idx = CAT_IDX[c]
        if not len(idx):
            continue
        attr, masks, _ = compile_category(c, hrv_cuts)
        P = post[attr][ITEM_I[idx]]
        if factorized_bp and attr == "bp":
            pp = P.reshape(-1, BP.a.n, BP.b.n)
            P = (pp.sum(2)[:, :, None] * pp.sum(1)[:, None, :]).reshape(len(idx), -1)
        opts = list(masks)
        S = np.stack([(P * masks[o]).sum(1) for o in opts], 1)
        S = S / np.maximum(S.sum(1, keepdims=True), 1e-12)
        preds[idx] = np.array(opts, dtype=object)[S.argmax(1)]
        conf[idx] = S.max(1)
        for j, n in enumerate(idx):
            probs[n] = dict(zip(opts, S[j]))
    return preds, conf, probs


def ece_of(conf, preds, nb=10):
    cr = np.asarray(preds, dtype=object) == ITEM_Y
    e, rel = 0.0, []
    for lo, hi in zip(np.linspace(0, 1, nb + 1)[:-1], np.linspace(0, 1, nb + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - cr[m].mean())
            rel.append((float(conf[m].mean()), float(cr[m].mean()), int(m.sum())))
    return float(e), rel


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


CONCEPTS = ["hr", "sdnn", "rmssd", "pnn50", "resp", "spo2", "age", "bmi"]


def concept_metrics(post, vpost):
    out = {}
    for a in CONCEPTS:
        v, ok = stated_values(tm, tp, a); vv, vok = stated_values(vm, vp, a)
        if ok.sum() < 30 or vok.sum() < 30:
            continue
        med = posterior_median(post, a)
        s_val = cdf_scores(vpost, a, vv)[vok]; n = len(s_val)
        q = np.quantile(s_val, min(1.0, np.ceil((n + 1) * 0.9) / n), method="higher")
        lo, hi = conformal_interval(post, a, q)
        out[a] = {"mae": float(np.abs(med - v)[ok].mean()), "cov90": float(((v >= lo) & (v <= hi))[ok].mean()),
                  "width90": float((hi - lo)[ok].mean()), "n": int(ok.sum()),
                  "n_sources": int(len(np.unique(dsn[ok])))}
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
        if ok.sum() < 30 or truth[ok].all() or not truth[ok].any():
            continue
        out[q] = {"ok": ok, "score": score, "truth": truth, "auroc": float(roc_auc_score(truth[ok], score[ok])),
                  "n": int(ok.sum()), "pos": float(truth[ok].mean()), "sources": sorted(set(dsn[ok]))}
    return out


def load_pa(path):
    m = PropAlignModel(); m.load_state_dict(torch.load(path)); m.eval(); return m


def sup_preds(path):
    from train import SupModel
    sm = SupModel(); sm.load_state_dict(torch.load(path)); sm.eval()
    with torch.no_grad():
        outs = [sm(torch.from_numpy(Xte[i:i + 512])) for i in range(0, len(Xte), 512)]
    lg = {c: torch.cat([o[c] for o in outs]).numpy() for c in QA_CATS}
    p = np.empty(len(items), dtype=object)
    for c in CATS:
        idx = CAT_IDX[c]
        p[idx] = np.array(SCHEMA[c]["answers"], dtype=object)[lg[c][ITEM_I[idx]].argmax(1)]
    return p


# ================================================================== main models
print("main models ...", flush=True)
pa = load_pa(os.path.join(RUNS, "propalign.pt"))
post, vpost = predict_posteriors(pa, Xte), predict_posteriors(pa, Xva)
pa_pred, pa_conf, pa_prob = answers(post)
M = {"PropAlign (zero-shot)": pa_pred}

rng = np.random.default_rng(0)
M["Chance"] = np.array([SCHEMA[c]["answers"][rng.integers(len(SCHEMA[c]["answers"]))] for c in ITEM_CAT], dtype=object)
tr_qa = [parse_qa(q) for q in load_split(DATA, "train")["qa"]]
prior = {c: max(SCHEMA[c]["answers"], key=lambda o: sum(q.get(c) == o for q in tr_qa)) for c in CATS}
M["Majority*"] = np.array([prior[c] for c in ITEM_CAT], dtype=object)

HAVE_CLIP = os.path.exists(os.path.join(RUNS, "clip.pt"))
if HAVE_CLIP:
    from sentence_transformers import SentenceTransformer  # noqa: E402
    from train import ClipModel  # noqa: E402
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    cm = ClipModel(384); cm.load_state_dict(torch.load(os.path.join(RUNS, "clip.pt"))); cm.eval()
    with torch.no_grad():
        zp = torch.cat([cm.embed_ppg(torch.from_numpy(Xte[i:i + 512])) for i in range(0, len(Xte), 512)]).numpy()

    def clip_preds(with_defs=True):
        out = np.empty(len(items), dtype=object)
        for c in CATS:
            idx = CAT_IDX[c]
            defs = compile_category(c)[2]
            nice = c.replace("_", " ").replace("category", "").replace("label", "").strip()
            opts = SCHEMA[c]["answers"]; protos = []
            for o in opts:
                on = o.replace("_", " ")
                prompts = [f"{nice}: {on}.", f"The PPG shows {on} ({nice})."]
                if with_defs:
                    prompts.append(f"{nice} is {on}, i.e. {defs.get(o, on)}.")
                with torch.no_grad():
                    e = cm.embed_text(torch.from_numpy(st.encode(prompts, normalize_embeddings=True))).mean(0)
                protos.append(torch.nn.functional.normalize(e, dim=0).numpy())
            S = zp[ITEM_I[idx]] @ np.stack(protos, 1)
            out[idx] = np.array(opts, dtype=object)[S.argmax(1)]
        return out

    M["CLIP-style (zero-shot)"] = clip_preds(True)
    R["clip_no_definitions"] = summarize(clip_preds(False))["mean"]

M["Supervised CE*"] = sup_preds(os.path.join(RUNS, "supervised.pt"))

# k-shot cut-points: recalibrate ordinal cut-points on the posterior median with k labels per class
med_te = {a: posterior_median(post, a) for a in set(ORDINAL.values())}
med_va = {a: posterior_median(vpost, a) for a in set(ORDINAL.values())}
VI = {c: [(i, a) for i, cc, a in vitems if cc == c] for c in ORDINAL}


def kshot_preds(k, seed, base=None):
    r = np.random.default_rng(seed)
    out = np.array(pa_pred if base is None else base, dtype=object, copy=True)
    for c, attr in ORDINAL.items():
        if not VI[c] or not len(CAT_IDX[c]):
            continue
        vi, vl = zip(*VI[c])
        opts = [o for o in ORD_OPTIONS[c] if o in set(vl)]
        if len(opts) < 2:
            continue
        f = calibrate_cuts(med_va[attr][list(vi)], vl, ORD_OPTIONS[c], k, r)
        out[CAT_IDX[c]] = f(med_te[attr][ITEM_I[CAT_IDX[c]]]).astype(object)
    return out


M["PropAlign (10-shot cut-points)*"] = kshot_preds(10, 0)
R["main"] = {m: summarize(p) for m, p in M.items()}
for m in R["main"]:
    print(f"{m:34s}", {CAT_SHORT.get(k, k): round(v["bal_acc"], 3) for k, v in R["main"][m].items()}, flush=True)

print("bootstrap ...", flush=True)
reps = 60 if FAST else 300
R["main_ci"] = {m: bootstrap(p, reps) for m, p in M.items()}
R["main_ci_defined"] = {m: bootstrap(p, reps, cats=DEFINED) for m, p in M.items()}
R["bp_factorized"] = summarize(answers(post, factorized_bp=True)[0])["blood_pressure_category"]
R["bp_joint"] = R["main"]["PropAlign (zero-shot)"]["blood_pressure_category"]

# ---------------------------------------------------------------- per-source breakdown
R["per_source"] = {}
for m in ["PropAlign (zero-shot)", "Supervised CE*", "CLIP-style (zero-shot)", "Majority*"]:
    if m not in M:
        continue
    R["per_source"][m] = {}
    for d in np.unique(ITEM_DS):
        s = summarize(M[m], ITEM_DS == d)
        R["per_source"][m][d] = {k: v["bal_acc"] for k, v in s.items() if k in CATS}

# ---------------------------------------------------------------- definition sensitivity (HRV)
HRV = ["hrv_sdnn_category", "hrv_rmssd_category", "hrv_pnn50_category"]
bench_pred = answers(post, hrv_cuts=BENCH_CUTS)[0]
sb, st_ = summarize(bench_pred), R["main"]["PropAlign (zero-shot)"]
R["definitions"] = {"textbook": {c: st_[c]["bal_acc"] for c in HRV if c in st_},
                    "benchmark": {c: sb[c]["bal_acc"] for c in HRV if c in sb},
                    "kshot10": {c: R["main"]["PropAlign (10-shot cut-points)*"][c]["bal_acc"] for c in HRV if c in st_},
                    "supervised": {c: R["main"]["Supervised CE*"][c]["bal_acc"] for c in HRV if c in st_},
                    "bench_cuts": BENCH_CUTS}
R["main_benchmark_defs"] = summarize(bench_pred)

# ---------------------------------------------------------------- label efficiency
ks = [1, 2, 5, 10, 25, 50, 100]
R["kshot_curve"] = {k: [summarize(kshot_preds(k, s))["mean"]["bal_acc"] for s in range(3 if FAST else 5)] for k in ks}
R["kshot_curve_defined"] = {k: [summarize(kshot_preds(k, s))["mean_defined"]["bal_acc"] for s in range(3 if FAST else 5)]
                            for k in ks}

# ---------------------------------------------------------------- concepts + conformal
R["concepts"] = concept_metrics(post, vpost)
cov_curve = {}
for a in ["hr", "sdnn", "rmssd", "resp"]:
    if a not in R["concepts"]:
        continue
    v, ok = stated_values(tm, tp, a); vv, vok = stated_values(vm, vp, a)
    s_val = cdf_scores(vpost, a, vv)[vok]; n = len(s_val); row = []
    for alpha in [0.5, 0.4, 0.3, 0.2, 0.1, 0.05]:
        q = np.quantile(s_val, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
        lo, hi = conformal_interval(post, a, q)
        row.append((1 - alpha, float(((v >= lo) & (v <= hi))[ok].mean())))
    cov_curve[a] = row
R["coverage_curve"] = cov_curve

# ---------------------------------------------------------------- compositional queries
Q = query_eval(post)
clipq = {}
if HAVE_CLIP:
    for q in Q:
        nl = q.replace("HR", "heart rate").replace(">=", "at least").replace(">", "above").replace("<", "below")
        with torch.no_grad():
            e = cm.embed_text(torch.from_numpy(st.encode([nl], normalize_embeddings=True)))[0].numpy()
        clipq[q] = zp @ e
R["compositional"] = {q: {"propalign": Q[q]["auroc"], "n": Q[q]["n"], "pos": Q[q]["pos"], "sources": Q[q]["sources"],
                          "clip": float(roc_auc_score(Q[q]["truth"][Q[q]["ok"]], clipq[q][Q[q]["ok"]])) if q in clipq
                          else None} for q in Q}

R["answer_ece"], R["reliability"] = ece_of(pa_conf, pa_pred)

# ---------------------------------------------------------------- cross-source: wearables held out of training
f_pa_nw, f_sp_nw = os.path.join(RUNS, "propalign_nowear.pt"), os.path.join(RUNS, "supervised_nowear.pt")
if os.path.exists(f_pa_nw):
    print("cross-source ...", flush=True)
    pnw = predict_posteriors(load_pa(f_pa_nw), Xte)
    pa_nw_pred = answers(pnw)[0]
    CS = {"PropAlign (in-domain)": pa_pred, "PropAlign (wearables unseen)": pa_nw_pred,
          "Supervised CE* (in-domain)": M["Supervised CE*"]}
    if os.path.exists(f_sp_nw):
        CS["Supervised CE* (wearables unseen)"] = sup_preds(f_sp_nw)
    R["cross_source"] = {}
    wear_mask = np.isin(ITEM_DS, WEAR)
    for m, p in CS.items():
        R["cross_source"][m] = {"all_wear": summarize(p, wear_mask),
                                "per_ds": {d: summarize(p, ITEM_DS == d) for d in WEAR if (ITEM_DS == d).any()}}
    # concept-level transfer: HR MAE on wearable windows with a stated HR
    v, ok = stated_values(tm, tp, "hr"); okw = ok & np.isin(dsn, WEAR)
    R["cross_source_hr_mae"] = {"in-domain": float(np.abs(posterior_median(post, "hr") - v)[okw].mean()),
                                "unseen": float(np.abs(posterior_median(pnw, "hr") - v)[okw].mean()),
                                "n": int(okw.sum())}

# ------------------------------------------------------------------ deletion test (faithfulness)
print("deletion test ...", flush=True)
okd = np.where(tp["sdnn"] & tp["hr"])[0]
okd = np.random.default_rng(1).permutation(okd)[:400]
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

# ================================================================== ablations
ABL = os.path.join(RUNS, "ablations")
if not SKIP_ABL and os.path.isdir(ABL):
    print("ablations ...", flush=True)
    A = {}
    for tag, kind in [("propalign_base", "pa"), ("propalign_nocrps", "pa"), ("regress_base", "rg"),
                      ("propalign_coarse50", "pa"), ("propalign_coarse90", "pa"), ("regress_coarse90", "rg"),
                      ("propalign_n10k", "pa"), ("propalign_n40k", "pa")]:
        f = os.path.join(ABL, tag + ".pt")
        if not os.path.exists(f) or not os.path.exists(os.path.join(ABL, tag + "_trainlog.json")):
            continue
        if kind == "pa":
            m = load_pa(f); p_, vp_ = predict_posteriors(m, Xte), predict_posteriors(m, Xva)
        else:
            m = RegressModel(); m.load_state_dict(torch.load(f)); sig = regress_sigma(m)
            p_, _ = regress_posteriors(m, Xte, sig); vp_, _ = regress_posteriors(m, Xva, sig)
        pr_, cf_, _ = answers(p_); s = summarize(pr_); c = concept_metrics(p_, vp_); q = query_eval(p_)
        A[tag] = {"zs_bal_acc": s["mean"]["bal_acc"], "zs_bal_acc_defined": s["mean_defined"]["bal_acc"],
                  "per_cat": {k: s[k]["bal_acc"] for k in CATS if k in s},
                  "concepts": c, "query_auroc": float(np.mean([q[k]["auroc"] for k in q])) if q else None,
                  "ece": ece_of(cf_, pr_)[0]}
        print(tag, round(A[tag]["zs_bal_acc"], 4), round(A[tag]["zs_bal_acc_defined"], 4), flush=True)
    R["ablations"] = A


# ================================================================== figures
def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=400, bbox_inches="tight")
    plt.close(fig)


R["examples"] = []
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
json.dump(R, open(OUTJ, "w"), indent=1, default=float)
import figs_pulselm  # noqa: E402
figs_pulselm.make(R, FIG)

# Fig: concepts (3 hexbins + coverage curve)
fig, axs = plt.subplots(1, 4, figsize=(7.16, 1.9), gridspec_kw={"wspace": 0.45})
for ax, (a, lim, logs) in zip(axs[:3], [("hr", (35, 160), False), ("sbp", (60, 200), False), ("sdnn", (2, 300), True)]):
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
              yscale="log" if logs else "linear")
    ax.plot(lim, lim, color="#d1603d", lw=0.8, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("stated " + lab, fontsize=6.8); ax.set_ylabel("posterior median", fontsize=6.8)
    ax.set_title(f"MAE {R['concepts'][a]['mae']:.1f}  (n={int(ok.sum())})", fontsize=7)
ax = axs[3]
for a, c in zip(cov_curve, ["#2b5c8a", "#d1603d", "#e1a03c", "#3d8b5d"]):
    nom, emp = zip(*cov_curve[a]); ax.plot(nom, emp, "o-", ms=2.5, lw=1, color=c, label=a.upper())
ax.plot([0.45, 1], [0.45, 1], color="#999", lw=0.7, ls="--")
ax.set_xlabel("nominal coverage", fontsize=6.8); ax.set_ylabel("empirical coverage", fontsize=6.8)
ax.legend(fontsize=5.8, loc="lower right"); ax.set_title("Conformal intervals", fontsize=7)
save(fig, "fig_concepts")

# Fig: compositional ROC + deletion
qs = list(Q)[:3]
fig, axs = plt.subplots(1, len(qs) + 1, figsize=(7.16, 1.85), gridspec_kw={"wspace": 0.55})
for ax, q in zip(axs[:len(qs)], qs):
    ok, tr_ = Q[q]["ok"], Q[q]["truth"]
    curves = [(Q[q]["score"], COL["propalign"], "PropAlign")] + ([(clipq[q], COL["clip"], "CLIP-style")] if q in clipq else [])
    for j_, (sc, c, nm) in enumerate(curves):
        f_, t_, _ = roc_curve(tr_[ok], sc[ok])
        ax.plot(f_, t_, color=c, lw=1.2)
        # AUROC printed in the empty lower-right corner (no curve passes there) instead of a legend box
        ax.text(0.98, 0.17 - 0.12 * j_, f"{nm} {roc_auc_score(tr_[ok], sc[ok]):.3f}", color=c, fontsize=5.6,
                ha="right", va="bottom", transform=ax.transAxes)
    ax.plot([0, 1], [0, 1], color="#bbb", lw=0.6, ls="--")
    ax.set_title(q.replace(">=", "≥").replace(" and ", " ∧ "), fontsize=6.6)
    ax.set_xlabel("FPR", fontsize=6.8); ax.set_ylabel("TPR", fontsize=6.8)
ax = axs[-1]
fr = np.array(del_curve["frac"]) * 100
for a_, c_ in [("sdnn", "#d1603d"), ("sbp", "#2b5c8a"), ("hr", "#3d8b5d")]:
    ax.plot(fr, del_curve[f"{a_}_saliency"], "o-", color=c_, ms=2.5, lw=1.1, label=a_.upper())
    ax.plot(fr, del_curve[f"{a_}_random"], ":", color=c_, lw=1)
ax.plot([], [], "-", color="#555", lw=1.1, label="salient"); ax.plot([], [], ":", color="#555", lw=1, label="random")
ax.set_xlabel("% samples zeroed", fontsize=6.8)
ax.set_ylabel("change of estimate (%)", fontsize=6.8)
ax.set_ylim(-4, 1.45 * max(max(del_curve[k]) for k in del_curve if k != "frac"))  # headroom so the legend sits above the curves
ax.legend(fontsize=5.0, loc="upper left", ncol=2, handlelength=1.3, columnspacing=0.8, labelspacing=0.25); ax.set_title("Saliency faithfulness", fontsize=7)
save(fig, "fig_queries")

# Fig: two explanation examples (an HRV and a BP answer)
fig, axs = plt.subplots(2, 2, figsize=(3.5, 2.55), gridspec_kw={"width_ratios": [1.7, 1], "hspace": 0.9, "wspace": 0.22})
ex_items = []
for c, want, pmin in [("hrv_sdnn_category", "low", 0.9), ("blood_pressure_category", None, 0.4)]:
    cand = [(n, i, cc, a) for n, (i, cc, a) in enumerate(items)
            if cc == c and pa_pred[n] == a and (a == want if want else a != "normal")]
    cand = [x for x in cand if max(pa_prob[x[0]].values()) > pmin] or cand
    if cand:
        ex_items.append(cand[len(cand) // 3])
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
    ax.set_yticks([]); ax.set_xlabel("time (s)", fontsize=5.8, labelpad=1); ax.tick_params(labelsize=5.5)
    pp = pa_prob[n]
    nice = lambda o: o.replace("hypertension_stage", "stage ").replace("_", " ")
    ax.set_title(f"{CAT_SHORT[c]}: '{nice(max(pp, key=pp.get))}', P={max(pp.values()):.2f} (correct)",
                 fontsize=6, loc="left")
    ax = axs[row, 1]
    p = post[attr][i]
    if attr in NUM_ATTRS:
        Aa = NUM_ATTRS[attr]; _, masks, _ = compile_category(c)
        for (o, mk), col in zip(masks.items(), ["#d1603d", "#3d8b5d", "#e1a03c"]):
            ax.bar(Aa.centers[mk], p[mk], width=np.diff(Aa.edges)[mk], color=col, label=o, lw=0)
        ax.set_xscale("log"); ax.set_xlabel(f"{attr.upper()} (ms)", fontsize=5.8, labelpad=1)
        ax.legend(fontsize=4.8, handlelength=0.8, borderpad=0.1, labelspacing=0.2); ax.tick_params(labelsize=5.5)
    else:
        st2 = bp_stage_masks(); reg = np.zeros(BP.n)
        for k_, nm in enumerate(["normal", "elevated", "hypertension_stage1", "hypertension_stage2", "hypertensive_crisis"]):
            reg[st2[nm]] = k_
        cmp = matplotlib.colors.ListedColormap(["#d9f0d3", "#fee8a8", "#fdc086", "#f4a582", "#d6604d"])
        ax.imshow(reg.reshape(BP.a.n, BP.b.n).T, origin="lower", aspect="auto", cmap=cmp, alpha=0.8,
                  extent=[BP.a.edges[0], BP.a.edges[-1], BP.b.edges[0], BP.b.edges[-1]])
        pb = p.reshape(BP.a.n, BP.b.n)
        ax.contour(BP.a.centers, BP.b.centers, pb.T, levels=np.quantile(pb[pb > 0], [0.8, 0.95, 0.99]),
                   colors=["#2b5c8a"], linewidths=0.7)
        ax.set_xlim(70, 200); ax.set_ylim(30, 125); ax.set_xlabel("SBP (mmHg)", fontsize=5.8, labelpad=1)
        ax.set_ylabel("DBP", fontsize=5.8, labelpad=1); ax.tick_params(labelsize=5.5)
    ax.set_title("posterior", fontsize=6)
save(fig, "fig_explain")

R["examples"] = [{"item": int(n), "window": int(i), "source": str(dsn[i]), "category": c, "truth": a,
                  "probs": {k: float(v) for k, v in pa_prob[n].items()}, "text": str(te["text"][i])}
                 for n, i, c, a in ex_items[:2]]
json.dump(R, open(OUTJ, "w"), indent=1, default=float)
print(json.dumps({k: R.get(k) for k in ["main_ci", "main_ci_defined", "bp_factorized", "bp_joint", "clip_no_definitions",
                                        "answer_ece", "compositional", "definitions", "cross_source_hr_mae"]},
                 indent=1, default=float))
