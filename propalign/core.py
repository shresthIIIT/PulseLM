"""Shared data / model / loss code for PropAlign and the baselines."""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from proplang import ATTR_NAMES, ATTR_SIZES, BP, CAT_ATTRS, NUM_ATTRS, parse_text

# ---------------------------------------------------------------- QA labels
SCHEMA = json.load(open(os.path.join(os.path.dirname(__file__), "..", "benchmark", "scripts",
                                     "category_schema.json")))
ANSWER_REMAP = {
    "sqi_category": {"noisy_or_distorted": "noisy", "symmetric_unusual": "noisy"},
    "spo2_category": {"mild_hypoxemia": "abnormal", "moderate_hypoxemia": "abnormal",
                      "severe_hypoxemia": "abnormal"},
}
QA_CATS = [c for c in SCHEMA if c != "activity_label"]


def parse_qa(qa) -> Dict[str, str]:
    """{category: canonical answer} for one segment (benchmark conventions)."""
    if isinstance(qa, str):
        try:
            qa = json.loads(qa)
        except Exception:
            return {}
    out = {}
    if not isinstance(qa, dict):
        return out
    for cat, pl in qa.items():
        if cat not in QA_CATS or not isinstance(pl, dict):
            continue
        a = str(pl.get("answer", ""))
        a = ANSWER_REMAP.get(cat, {}).get(a, a)
        if a in SCHEMA[cat]["answers"]:
            out[cat] = a
    return out


# ---------------------------------------------------------------- data
def load_split(root: str, split: str):
    z = np.load(os.path.join(root, f"{split}.npz"), allow_pickle=True)
    return {k: z[k] for k in z.files}


def preprocess(sig: np.ndarray) -> np.ndarray:
    """(N,1250) -> (N,2,1250): per-segment z-score and its z-scored derivative."""
    x = sig.astype(np.float32)
    x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
    d = np.diff(x, axis=1, prepend=x[:, :1])
    d = (d - d.mean(1, keepdims=True)) / (d.std(1, keepdims=True) + 1e-6)
    return np.stack([x, d], 1)


def build_targets(texts) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Compile every description into proposition masks.
    Returns masks[attr] (N, n_bins) bool and present[attr] (N,) bool."""
    N = len(texts)
    masks = {a: np.zeros((N, ATTR_SIZES[a]), bool) for a in ATTR_NAMES}
    present = {a: np.zeros(N, bool) for a in ATTR_NAMES}
    for i, t in enumerate(texts):
        for p in parse_text(t):
            masks[p.attr][i] = p.mask
            present[p.attr][i] = True
    return masks, present


# ---------------------------------------------------------------- encoder
class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.sk = (nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))
                   if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        h = F.gelu(self.b1(self.c1(x)))
        return F.gelu(self.b2(self.c2(h)) + self.sk(x))


class PPGEncoder(nn.Module):
    """Light 1-D ResNet (~1.1 M params) suitable for CPU training."""

    def __init__(self, dim=256, widths=(32, 64, 128, 192)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(2, widths[0], 9, 2, 4, bias=False), nn.BatchNorm1d(widths[0]), nn.GELU())
        layers, c = [], widths[0]
        for w in widths:
            layers += [ResBlock(c, w, 2), ResBlock(w, w, 1)]
            c = w
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(2 * c, dim), nn.GELU(), nn.Dropout(0.1), nn.Linear(dim, dim))
        self.dim = dim

    def forward(self, x):
        h = self.body(self.stem(x))
        h = torch.cat([h.mean(-1), h.amax(-1)], 1)
        return self.head(h)


class PropAlignModel(nn.Module):
    """Encoder + one discretised posterior head per physiological attribute."""

    def __init__(self, dim=256):
        super().__init__()
        self.enc = PPGEncoder(dim)
        self.heads = nn.ModuleDict({a: nn.Linear(dim, n) for a, n in ATTR_SIZES.items()})

    def forward(self, x) -> Dict[str, torch.Tensor]:
        z = self.enc(x)
        return {a: h(z) for a, h in self.heads.items()}


# ---------------------------------------------------------------- losses
def _crps_censored(p: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Interval-censored CRPS on a 1-D ordinal posterior.
    Target CDF is 0 below the allowed interval, 1 above it, free inside."""
    # CDF_k = P(y <= bin k). If allowed bins are [lo, hi]:
    #   k <  lo -> target CDF 0 ;  k >= hi -> target CDF 1 ;  lo <= k < hi -> free.
    cdf = p.cumsum(-1)
    mf = m.float()
    below = (mf.cumsum(-1) == 0).float()                       # k < lo
    at_or_above_hi = (mf.flip(-1).cumsum(-1).flip(-1) <= mf).float() * (mf.cumsum(-1) > 0).float()
    err = below * cdf ** 2 + at_or_above_hi * (1 - cdf) ** 2
    return err.mean(-1)


def propalign_loss(out: Dict[str, torch.Tensor], masks: Dict[str, torch.Tensor],
                   present: Dict[str, torch.Tensor], crps_w: float = 5.0):
    """Set-censored log-likelihood (+ ordinal CRPS for numeric attributes)."""
    total, logs = 0.0, {}
    for a, logit in out.items():
        pr = present[a]
        if pr.sum() == 0:
            continue
        lg, m = logit[pr], masks[a][pr]
        lse_all = torch.logsumexp(lg, -1)
        lse_in = torch.logsumexp(lg.masked_fill(~m, -1e4), -1)
        nll = (lse_all - lse_in).mean()
        loss = nll
        if a in NUM_ATTRS:
            loss = loss + crps_w * _crps_censored(lg.softmax(-1), m).mean()
        elif a == "bp":
            p = lg.softmax(-1).view(-1, BP.a.n, BP.b.n)
            mm = m.view(-1, BP.a.n, BP.b.n)
            ma, mb = mm.any(2), mm.any(1)
            loss = loss + crps_w * 0.5 * (_crps_censored(p.sum(2), ma).mean() + _crps_censored(p.sum(1), mb).mean())
        total = total + loss
        logs[a] = float(nll)
    return total, logs


# ---------------------------------------------------------------- inference
@torch.no_grad()
def predict_posteriors(model: PropAlignModel, X: np.ndarray, bs: int = 512) -> Dict[str, np.ndarray]:
    model.eval()
    outs: Dict[str, List[np.ndarray]] = {a: [] for a in ATTR_NAMES}
    for i in range(0, len(X), bs):
        o = model(torch.from_numpy(X[i:i + bs]))
        for a in ATTR_NAMES:
            outs[a].append(o[a].softmax(-1).numpy())
    return {a: np.concatenate(v) for a, v in outs.items()}


def dataset_balanced_weights(ds_names: np.ndarray, extra: Optional[np.ndarray] = None) -> np.ndarray:
    u, inv, cnt = np.unique(ds_names, return_inverse=True, return_counts=True)
    w = 1.0 / np.sqrt(cnt[inv])            # sqrt-balanced across source datasets
    return w / w.mean()


# ---------------------------------------------------------------- ablation helpers
import re as _re


def _bp_stage(s, d):
    if s > 180 or d > 120:
        return "hypertensive crisis"
    if s >= 140 or d >= 90:
        return "hypertension stage 2"
    if s >= 130 or d >= 80:
        return "hypertension stage 1"
    if s >= 120:
        return "elevated"
    return "normal"


def _hr_phrase(h):
    return "is bradycardic" if h < 60 else "is tachycardic" if h > 100 else "is within the normal range"


def coarsen_text(t: str) -> str:
    """Replace stated HR / BP numbers by category words only (vague language),
    e.g. 'BP 148/92 mmHg' -> 'blood pressure in the hypertension stage 2 range'."""
    bp = lambda m: f"blood pressure in the {_bp_stage(float(m.group(1)), float(m.group(2)))} range"
    t = _re.sub(r"Blood pressure: (\d+)/(\d+) mmHg(?: \([^)]*\))?", bp, t)
    t = _re.sub(r"BP (\d+)/(\d+) mmHg", bp, t)
    t = _re.sub(r"Systolic blood pressure is (\d+) mmHg and diastolic blood pressure is (\d+) mmHg", bp, t)
    hr = lambda m: f"heart rate {_hr_phrase(float(m.group(1)))}"
    t = _re.sub(r"heart rate: (\d+) bpm(?: \([^)]*\))?", hr, t)
    t = _re.sub(r"HR (\d+) bpm", hr, t)
    t = _re.sub(r"heart rate is (\d+) bpm(?:, i\.e\. \w+)?", hr, t)
    t = _re.sub(r"MeanNN=[\d.]+ms, ", "", t)
    return t


REG_KEYS = ["hr", "sdnn", "rmssd", "pnn50", "resp", "spo2", "age", "bmi", "sbp", "dbp"]
_LOG_KEYS = {"sdnn", "rmssd"}


def regression_targets(masks, present):
    """Point targets from *exact* numeric propositions only (vague ones are unusable)."""
    t, ok = {}, {}
    for k in REG_KEYS:
        if k in ("sbp", "dbp"):
            mm = masks["bp"].reshape(len(masks["bp"]), BP.a.n, BP.b.n)
            marg = mm.any(2) if k == "sbp" else mm.any(1)
            A = BP.a if k == "sbp" else BP.b
            okk = present["bp"] & (marg.sum(1) <= 2)
        else:
            marg, A = masks[k], NUM_ATTRS[k]
            okk = present[k] & (marg.sum(1) <= 2)
        v = (marg * A.centers).sum(1) / np.maximum(marg.sum(1), 1)
        if k in _LOG_KEYS:
            v = np.log(np.maximum(v, 1.0))
        t[k], ok[k] = v.astype(np.float32), okk
    return t, ok


class RegressModel(nn.Module):
    """Ablation: same encoder, but point (Huber) regression of each concept."""

    def __init__(self, dim=256):
        super().__init__()
        self.enc = PPGEncoder(dim)
        self.reg = nn.Linear(dim, len(REG_KEYS))
        self.cat = nn.ModuleDict({a: nn.Linear(dim, c.n) for a, c in CAT_ATTRS.items()})
        self.register_buffer("mu", torch.zeros(len(REG_KEYS)))
        self.register_buffer("sd", torch.ones(len(REG_KEYS)))

    def forward(self, x):
        z = self.enc(x)
        r = self.reg(z)
        out = {k: r[:, i] * self.sd[i] + self.mu[i] for i, k in enumerate(REG_KEYS)}
        out["_z"], out["_mu"], out["_sd"] = r, self.mu, self.sd
        out.update({a: h(z) for a, h in self.cat.items()})
        return out


def regression_loss(out, t, ok, cmask, cpres):
    loss = 0.0
    for i, k in enumerate(REG_KEYS):
        if ok[k].sum() == 0:
            continue
        tz = (t[k][ok[k]] - out["_mu"][i]) / out["_sd"][i]          # standardised units
        loss = loss + F.huber_loss(out["_z"][ok[k], i], tz, delta=1.0)
    for a in cmask:
        pr = cpres[a]
        if pr.sum() == 0:
            continue
        lg, m = out[a][pr], cmask[a][pr]
        loss = loss + (torch.logsumexp(lg, -1) - torch.logsumexp(lg.masked_fill(~m, -1e4), -1)).mean()
    return loss
