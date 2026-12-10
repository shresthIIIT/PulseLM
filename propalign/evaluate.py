"""Evaluate PropAlign vs. baselines on the PulseLM test split.

Reports
  A. Zero-shot clinical QA (12 categories): PropAlign (definition compilation)
     vs CLIP-style prompt matching vs chance; supervised CE as upper bound.
  B. Few-shot cut-point calibration (k labelled examples / class, val split).
  C. Concept accuracy: MAE of posterior median vs values stated in the text.
  D. Conformal concept intervals: coverage / width at 90 % on test.
  E. Unseen compositional queries (e.g. "HR > 90 and SDNN < 30"): AUROC.
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from core import (QA_CATS, SCHEMA, PropAlignModel, build_targets, load_split, parse_qa, predict_posteriors,
                  preprocess)
from proplang import BP, NUM_ATTRS, compile_category, compile_query

ORDINAL = {"heart_rate_category": "hr", "hrv_sdnn_category": "sdnn", "hrv_rmssd_category": "rmssd",
           "hrv_pnn50_category": "pnn50", "rr_category": "resp", "spo2_category": "spo2"}


def qa_items(split):
    rows = []
    for i, q in enumerate(split["qa"]):
        for c, a in parse_qa(q).items():
            rows.append((i, c, a, split["dataset"][i]))
    return rows


def metrics(y, p):
    return {"n": len(y), "acc": float(np.mean(np.array(y) == np.array(p))),
            "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
            "bal_acc": float(balanced_accuracy_score(y, p))}


def summarize(items, preds):
    by = defaultdict(lambda: ([], []))
    for (i, c, a, d), p in zip(items, preds):
        by[c][0].append(a); by[c][1].append(p)
    per = {c: metrics(*by[c]) for c in sorted(by)}
    allc = [per[c] for c in per]
    per["MEAN_over_categories"] = {k: float(np.mean([m[k] for m in allc])) for k in ["acc", "macro_f1", "bal_acc"]}
    per["MEAN_over_categories"]["n"] = int(sum(m["n"] for m in allc))
    return per


# ------------------------------------------------------------------ PropAlign
def propalign_option_probs(post, cat, i, hrv_cuts=None):
    attr, masks, _ = compile_category(cat, hrv_cuts)
    p = post[attr][i]
    return {o: float((p * m).sum()) for o, m in masks.items()}


def posterior_median(post, attr):
    if attr == "bp":
        raise ValueError
    c = post[attr].cumsum(1)
    idx = (c < 0.5).sum(1)
    return NUM_ATTRS[attr].centers[np.minimum(idx, NUM_ATTRS[attr].n - 1)]


def bp_medians(post):
    p = post["bp"].reshape(-1, BP.a.n, BP.b.n)
    out = []
    for marg, A in [(p.sum(2), BP.a), (p.sum(1), BP.b)]:
        idx = (marg.cumsum(1) < 0.5).sum(1)
        out.append(A.centers[np.minimum(idx, A.n - 1)])
    return out


def calibrate_cuts(med_val, y_val, options, k, rng):
    """Few-shot: pick ordinal cut-points on the posterior median using k labelled
    examples per class (grid search on balanced accuracy)."""
    y_val = np.asarray(y_val)
    sel = np.concatenate([rng.permutation(np.where(y_val == o)[0])[:k] for o in options])
    m, y = med_val[sel], y_val[sel]
    grid = np.unique(np.quantile(med_val, np.linspace(0.01, 0.99, 60)))
    best, bc = -1, None
    if len(options) == 2:
        for t in grid:
            for lo_name in [options[0], options[1]]:
                hi_name = options[1] if lo_name == options[0] else options[0]
                p = np.where(m < t, lo_name, hi_name)
                s = balanced_accuracy_score(y, p)
                if s > best:
                    best, bc = s, (t, lo_name, hi_name)
        t, lo_name, hi_name = bc
        return lambda v: np.where(v < t, lo_name, hi_name)
    lo_n, mid_n, hi_n = options  # ordinal 3-class: low < normal < high
    for i, t1 in enumerate(grid):
        for t2 in grid[i:]:
            p = np.where(m < t1, lo_n, np.where(m > t2, hi_n, mid_n))
            s = balanced_accuracy_score(y, p)
            if s > best:
                best, bc = s, (t1, t2)
    t1, t2 = bc
    return lambda v: np.where(v < t1, lo_n, np.where(v > t2, hi_n, mid_n))


ORD_OPTIONS = {"heart_rate_category": ["bradycardia", "normal", "tachycardia"],
               "hrv_sdnn_category": ["low", "normal", "high"], "hrv_rmssd_category": ["low", "normal", "high"],
               "hrv_pnn50_category": ["low", "normal", "high"], "rr_category": ["bradypnea", "normal", "tachypnea"],
               "spo2_category": ["abnormal", "normal"]}


# ------------------------------------------------------------------ conformal
def cdf_scores(post, attr, vals):
    A = NUM_ATTRS[attr]
    c = post[attr].cumsum(1)
    b = np.clip(np.searchsorted(A.edges, vals, side="right") - 1, 0, A.n - 1)
    Fy = c[np.arange(len(vals)), b] - 0.5 * post[attr][np.arange(len(vals)), b]
    return np.abs(Fy - 0.5)


def conformal_interval(post, attr, q):
    A = NUM_ATTRS[attr]
    c = post[attr].cumsum(1)
    lo_idx = (c < 0.5 - q).sum(1)
    hi_idx = (c < 0.5 + q).sum(1)
    return A.edges[np.clip(lo_idx, 0, A.n)], A.edges[np.clip(hi_idx + 1, 0, A.n)]


def stated_values(masks, present, attr):
    A = NUM_ATTRS[attr]
    m = masks[attr]
    v = (m * A.centers).sum(1) / np.maximum(m.sum(1), 1)
    exact = present[attr] & (m.sum(1) <= 2)        # only exact numbers, not vague words
    return v, exact


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/data/pulselm_subset")
    ap.add_argument("--runs", default="/home/user/PulseLM/propalign/runs")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.1)
    args = ap.parse_args()
    torch.set_num_threads(4)
    rng = np.random.default_rng(0)
    R = {}

    te, va = load_split(args.data, "test"), load_split(args.data, "validation")
    Xte, Xva = preprocess(te["signal"]), preprocess(va["signal"])
    items, vitems = qa_items(te), qa_items(va)

    pa = PropAlignModel(); pa.load_state_dict(torch.load(os.path.join(args.runs, "propalign.pt")))
    post, vpost = predict_posteriors(pa, Xte), predict_posteriors(pa, Xva)

    # ---- A. zero-shot QA ---------------------------------------------------
    preds = []
    for i, c, a, d in items:
        pr = propalign_option_probs(post, c, i)
        preds.append(max(pr, key=pr.get))
    R["propalign_zeroshot"] = summarize(items, preds)

    # chance / train-prior majority
    tr_qa = [parse_qa(q) for q in load_split(args.data, "train")["qa"]]
    prior = {c: max(SCHEMA[c]["answers"], key=lambda o: sum(q.get(c) == o for q in tr_qa)) for c in QA_CATS}
    R["majority_from_train_labels"] = summarize(items, [prior[c] for _, c, _, _ in items])
    R["uniform_random"] = summarize(items, [SCHEMA[c]["answers"][rng.integers(len(SCHEMA[c]["answers"]))]
                                            for _, c, _, _ in items])

    # CLIP zero-shot
    if os.path.exists(os.path.join(args.runs, "clip.pt")):
        from sentence_transformers import SentenceTransformer
        from train import ClipModel
        st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        cm = ClipModel(384); cm.load_state_dict(torch.load(os.path.join(args.runs, "clip.pt"))); cm.eval()
        with torch.no_grad():
            zp = torch.cat([cm.embed_ppg(torch.from_numpy(Xte[i:i + 512])) for i in range(0, len(Xte), 512)])
        proto = {}
        for c in QA_CATS:
            cc = compile_category(c)
            defs = cc[2] if cc else {}
            nice = c.replace("_", " ").replace("category", "").replace("label", "").strip()
            for o in SCHEMA[c]["answers"]:
                on = o.replace("_", " ")
                prompts = [f"{nice}: {on}.", f"The PPG shows {on} ({nice}).",
                           f"{nice} is {on}, i.e. {defs.get(o, on)}."]
                with torch.no_grad():
                    e = cm.embed_text(torch.from_numpy(st.encode(prompts, normalize_embeddings=True))).mean(0)
                proto[(c, o)] = torch.nn.functional.normalize(e, dim=0)
        cpreds = []
        for i, c, a, d in items:
            sims = {o: float(zp[i] @ proto[(c, o)]) for o in SCHEMA[c]["answers"]}
            cpreds.append(max(sims, key=sims.get))
        R["clip_zeroshot"] = summarize(items, cpreds)

    # supervised upper bound
    if os.path.exists(os.path.join(args.runs, "supervised.pt")):
        from train import SupModel
        sm = SupModel(); sm.load_state_dict(torch.load(os.path.join(args.runs, "supervised.pt"))); sm.eval()
        with torch.no_grad():
            outs = [sm(torch.from_numpy(Xte[i:i + 512])) for i in range(0, len(Xte), 512)]
        lg = {c: torch.cat([o[c] for o in outs]).numpy() for c in QA_CATS}
        R["supervised_upper_bound"] = summarize(items, [SCHEMA[c]["answers"][lg[c][i].argmax()]
                                                        for i, c, _, _ in items])

    # ---- B. few-shot cut-point calibration ---------------------------------
    fs_preds = []
    calib = {}
    for c, attr in ORDINAL.items():
        vy = [(i, a) for i, cc, a, _ in vitems if cc == c]
        if len({a for _, a in vy}) < len(ORD_OPTIONS[c]):
            continue
        vi, vlab = zip(*vy)
        med_v = posterior_median(vpost, attr)[list(vi)]
        calib[c] = calibrate_cuts(med_v, vlab, ORD_OPTIONS[c], args.k, rng)
    med_te = {a: posterior_median(post, a) for a in set(ORDINAL.values())}
    for i, c, a, d in items:
        if c in calib:
            fs_preds.append(str(calib[c](med_te[ORDINAL[c]][i:i + 1])[0]))
        else:
            fs_preds.append(preds[len(fs_preds)])
    R[f"propalign_{args.k}shot_cutpoints"] = summarize(items, fs_preds)

    # ---- C/D. concept accuracy + conformal intervals ----------------------
    tm, tp = build_targets(te["text"])
    vm, vp = build_targets(va["text"])
    conc = {}
    for attr in ["hr", "sdnn", "rmssd", "pnn50", "resp", "spo2", "age", "bmi"]:
        v, ok = stated_values(tm, tp, attr)
        vv, vok = stated_values(vm, vp, attr)
        if ok.sum() < 30 or vok.sum() < 30:
            continue
        med = posterior_median(post, attr)
        s_val = cdf_scores(vpost, attr, vv)[vok]
        n = len(s_val)
        qhat = np.quantile(s_val, min(1.0, np.ceil((n + 1) * (1 - args.alpha)) / n), method="higher")
        lo, hi = conformal_interval(post, attr, qhat)
        cover = ((v >= lo) & (v <= hi))[ok]
        conc[attr] = {"n_test": int(ok.sum()), "MAE_median": float(np.abs(med - v)[ok].mean()),
                      "MAE_predict_train_mean(ref)": float(np.abs(v[ok] - vv[vok].mean()).mean()),
                      "conformal_target": 1 - args.alpha, "coverage": float(cover.mean()),
                      "mean_width": float((hi - lo)[ok].mean())}
    # BP
    okb = tp["bp"] & (tm["bp"].sum(1) <= 4)
    if okb.sum() > 30:
        ms = tm["bp"].reshape(-1, BP.a.n, BP.b.n)
        sv = (ms.any(2) * BP.a.centers).sum(1) / np.maximum(ms.any(2).sum(1), 1)
        dv = (ms.any(1) * BP.b.centers).sum(1) / np.maximum(ms.any(1).sum(1), 1)
        s_med, d_med = bp_medians(post)
        conc["sbp"] = {"n_test": int(okb.sum()), "MAE_median": float(np.abs(s_med - sv)[okb].mean()),
                       "MAE_predict_mean(ref)": float(np.abs(sv[okb] - sv[okb].mean()).mean())}
        conc["dbp"] = {"n_test": int(okb.sum()), "MAE_median": float(np.abs(d_med - dv)[okb].mean()),
                       "MAE_predict_mean(ref)": float(np.abs(dv[okb] - dv[okb].mean()).mean())}
    R["concepts"] = conc

    # ---- E. unseen compositional queries ----------------------------------
    queries = {"HR > 90 and SDNN < 30": ("hr", "sdnn"),
               "HR < 70 and RMSSD > 40": ("hr", "rmssd"),
               "SBP >= 130 and HR > 80": ("bp", "hr"),
               "SpO2 < 96 and RESP > 18": ("spo2", "resp")}
    comp = {}
    for q, need in queries.items():
        ok = np.ones(len(Xte), bool)
        for a in need:
            ok &= tp[a] & (tm[a].sum(1) <= (4 if a == "bp" else 2))
        if ok.sum() < 50:
            continue
        atoms = compile_query(q)
        score = np.ones(len(Xte))
        truth = np.ones(len(Xte), bool)
        for a, m in atoms:
            score *= (post[a] * m).sum(1)
            truth &= (tm[a] & m).any(1)
        if truth[ok].all() or (~truth[ok]).all():
            continue
        comp[q] = {"n": int(ok.sum()), "pos_rate": float(truth[ok].mean()),
                   "propalign_auroc": float(roc_auc_score(truth[ok], score[ok]))}
        if "clip_zeroshot" in R:
            with torch.no_grad():
                nl = q.replace("HR", "heart rate").replace(">=", "at least").replace(">", "above").replace("<", "below")
                e = cm.embed_text(torch.from_numpy(st.encode([nl], normalize_embeddings=True)))[0]
                s2 = (zp @ e).numpy()
            comp[q]["clip_auroc"] = float(roc_auc_score(truth[ok], s2[ok]))
    R["compositional_queries"] = comp

    os.makedirs(args.runs, exist_ok=True)
    json.dump(R, open(os.path.join(args.runs, "results.json"), "w"), indent=1)
    # pretty table
    methods = [m for m in ["uniform_random", "majority_from_train_labels", "clip_zeroshot", "propalign_zeroshot",
                           f"propalign_{args.k}shot_cutpoints", "supervised_upper_bound"] if m in R]
    cats = sorted({c for _, c, _, _ in items}) + ["MEAN_over_categories"]
    lines = ["| category | n | " + " | ".join(methods) + " |", "|" + "---|" * (len(methods) + 2)]
    for c in cats:
        n = R["propalign_zeroshot"][c]["n"]
        lines.append(f"| {c} | {n} | " + " | ".join(f"{R[m][c]['macro_f1']:.3f}" for m in methods) + " |")
    table = "\n".join(lines)
    open(os.path.join(args.runs, "results_macroF1.md"), "w").write(table + "\n")
    print(table)
    print(json.dumps({"concepts": conc, "compositional": comp}, indent=1))


if __name__ == "__main__":
    main()
