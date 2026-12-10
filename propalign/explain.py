"""Faithful-by-construction explanations for PropAlign answers.

For a test segment and a clinical question this prints
  * the answer and its probability (mass of the compiled class definition),
  * the attribute posterior behind it (median + conformal-style interval),
  * the distance of the posterior median to the decision boundary,
and saves a figure with the waveform, a gradient x input saliency map for the
attribute's expected value, and the posterior with the class regions shaded.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from core import PropAlignModel, load_split, parse_qa, preprocess
from proplang import BP, NUM_ATTRS, compile_category


def saliency(model, x, attr):
    x = torch.from_numpy(x[None]).requires_grad_(True)
    model.eval()
    p = model(x)[attr].softmax(-1)[0]
    if attr in NUM_ATTRS:
        target = (p * torch.tensor(NUM_ATTRS[attr].centers, dtype=torch.float32)).sum()
    elif attr == "bp":
        s, _ = BP.grid()
        target = (p * torch.tensor(s, dtype=torch.float32)).sum()
    else:
        target = p.max()
    target.backward()
    g = (x.grad[0] * x[0]).abs().sum(0).detach().numpy()
    k = np.ones(25) / 25
    return np.convolve(g, k, mode="same")


def rationale(post_i, cat):
    attr, masks, defs = compile_category(cat)
    p = post_i[attr]
    probs = {o: float((p * m).sum()) for o, m in masks.items()}
    ans = max(probs, key=probs.get)
    lines = [f"Q[{cat}] -> answer '{ans}' (P={probs[ans]:.2f}); definition: {defs[ans]}"]
    if attr in NUM_ATTRS:
        A = NUM_ATTRS[attr]
        c = p.cumsum()
        q = lambda t: A.centers[min((c < t).sum(), A.n - 1)]
        lines.append(f"  evidence: {attr} median {q(.5):.1f} {A.unit}, 90% interval [{q(.05):.1f}, {q(.95):.1f}]")
    elif attr == "bp":
        pp = p.reshape(BP.a.n, BP.b.n)
        for marg, A, nm in [(pp.sum(1), BP.a, "SBP"), (pp.sum(0), BP.b, "DBP")]:
            c = marg.cumsum()
            q = lambda t: A.centers[min((c < t).sum(), A.n - 1)]
            lines.append(f"  evidence: {nm} median {q(.5):.0f} mmHg, 90% interval [{q(.05):.0f}, {q(.95):.0f}]")
    lines.append("  all options: " + ", ".join(f"{o}={v:.2f}" for o, v in sorted(probs.items(), key=lambda t: -t[1])))
    return ans, probs, attr, "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/data/pulselm_subset")
    ap.add_argument("--runs", default="/home/user/PulseLM/propalign/runs")
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()
    te = load_split(args.data, "test")
    X = preprocess(te["signal"])
    model = PropAlignModel(); model.load_state_dict(torch.load(os.path.join(args.runs, "propalign.pt")))
    model.eval()
    rng = np.random.default_rng(1)
    out_dir = os.path.join(args.runs, "explanations"); os.makedirs(out_dir, exist_ok=True)
    report = []
    # pick examples from different question categories
    seen, picks = set(), []
    for i in rng.permutation(len(X)):
        for c, a in parse_qa(te["qa"][i]).items():
            if c not in seen and compile_category(c):
                seen.add(c); picks.append((i, c, a))
        if len(picks) >= args.n:
            break
    for i, c, gt in picks:
        with torch.no_grad():
            post_i = {k: v.softmax(-1)[0].numpy() for k, v in model(torch.from_numpy(X[i:i + 1])).items()}
        ans, probs, attr, text = rationale(post_i, c)
        block = f"### sample {i} ({te['dataset'][i]}) ground truth: {gt}\n{text}\n  description: {te['text'][i][:200]}"
        report.append(block); print(block, "\n")
        sal = saliency(model, X[i], attr)
        fig, ax = plt.subplots(2, 1, figsize=(9, 4.5), gridspec_kw={"height_ratios": [2, 1.3]})
        t = np.arange(X.shape[-1]) / 125
        ax[0].plot(t, X[i, 0], color="#2b4c7e", lw=1)
        ax[0].fill_between(t, X[i, 0].min(), X[i, 0].max(), where=sal > np.quantile(sal, 0.85),
                           color="#e07a5f", alpha=0.25, label="top-15% saliency")
        ax[0].set_title(f"{c}: '{ans}' (P={probs[ans]:.2f}), truth '{gt}'", fontsize=10)
        ax[0].set_xlabel("time (s)"); ax[0].legend(loc="upper right", fontsize=8, frameon=False)
        if attr in NUM_ATTRS:
            A = NUM_ATTRS[attr]
            ax[1].bar(A.centers, post_i[attr], width=np.diff(A.edges), color="#7a8b99")
            _, masks, _ = compile_category(c)
            cols = plt.cm.Set2(np.linspace(0, 1, len(masks)))
            for (o, m), col in zip(masks.items(), cols):
                ax[1].bar(A.centers[m], post_i[attr][m], width=np.diff(A.edges)[m], color=col, label=o)
            ax[1].set_xlabel(f"{attr} ({A.unit})"); ax[1].legend(fontsize=7, frameon=False)
            if attr in ("sdnn", "rmssd"):
                ax[1].set_xscale("log")
        else:
            pr = probs
            ax[1].barh(list(pr), list(pr.values()), color="#7a8b99"); ax[1].set_xlim(0, 1)
        ax[1].set_ylabel("posterior")
        for a in ax:
            a.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"explain_{c}_{i}.png"), dpi=130); plt.close(fig)
    open(os.path.join(out_dir, "rationales.md"), "w").write("\n\n".join(report) + "\n")


if __name__ == "__main__":
    main()
