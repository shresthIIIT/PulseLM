"""Train PropAlign or one of the baselines on the cached PulseLM subset.

  --mode propalign   : ours. Text -> propositions -> set-censored likelihood.
                        Never sees QA labels or answer names.
  --mode clip        : CLIP-style PPG-text contrastive baseline (frozen
                        sentence encoder, multi-positive InfoNCE). Never sees
                        QA labels. Zero-shot via prompt similarity.
  --mode supervised  : upper bound; cross-entropy on the QA labels themselves.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core import (QA_CATS, SCHEMA, PPGEncoder, PropAlignModel, RegressModel, build_targets, coarsen_text,
                  dataset_balanced_weights, load_split, parse_qa, preprocess, propalign_loss, regression_loss,
                  regression_targets)
from proplang import ATTR_NAMES, CAT_ATTRS


def augment(x: torch.Tensor) -> torch.Tensor:
    """Label-preserving PPG augmentations (amplitude, noise, baseline, shift)."""
    B = x.shape[0]
    x = x * (1 + 0.1 * torch.randn(B, 1, 1))
    x = x + 0.05 * torch.randn_like(x) * (torch.rand(B, 1, 1) < 0.5)
    t = torch.linspace(0, 1, x.shape[-1])
    x = x + 0.2 * torch.randn(B, 1, 1) * torch.sin(2 * np.pi * (0.1 + 0.3 * torch.rand(B, 1, 1)) * t)
    sh = int(np.random.randint(0, 125))
    return torch.roll(x, sh, -1)


class ClipModel(nn.Module):
    def __init__(self, text_dim, dim=256, emb=128):
        super().__init__()
        self.enc = PPGEncoder(dim)
        self.pp = nn.Linear(dim, emb)
        self.tp = nn.Sequential(nn.Linear(text_dim, 256), nn.GELU(), nn.Linear(256, emb))
        self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))

    def embed_ppg(self, x):
        return F.normalize(self.pp(self.enc(x)), dim=-1)

    def embed_text(self, t):
        return F.normalize(self.tp(t), dim=-1)


class SupModel(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.enc = PPGEncoder(dim)
        self.heads = nn.ModuleDict({c: nn.Linear(dim, len(SCHEMA[c]["answers"])) for c in QA_CATS})

    def forward(self, x):
        z = self.enc(x)
        return {c: h(z) for c, h in self.heads.items()}


def text_embeddings(texts, cache):
    if os.path.exists(cache):
        return np.load(cache)
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    uniq, inv = np.unique(np.asarray(texts, dtype=str), return_inverse=True)
    print(f"encoding {len(uniq)} unique texts", flush=True)
    E = m.encode(list(uniq), batch_size=256, show_progress_bar=False, normalize_embeddings=True)
    E = E[inv].astype(np.float32)
    np.save(cache, E)
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/data/pulselm_subset")
    ap.add_argument("--mode", choices=["propalign", "clip", "supervised", "regress"], required=True)
    ap.add_argument("--crps_w", type=float, default=5.0, help="weight of the censored-CRPS term (0 = ablation)")
    ap.add_argument("--n_train", type=int, default=0, help="use a random subset of this many training windows")
    ap.add_argument("--coarsen", type=float, default=0.0,
                    help="fraction of training texts whose HR/BP numbers are replaced by category words only")
    ap.add_argument("--exclude_ds", default="", help="comma-separated sources to hold out of training")
    ap.add_argument("--tag", default="", help="suffix for the checkpoint / log names")
    ap.add_argument("--out", default="/home/user/PulseLM/propalign/runs")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--steps_per_epoch", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)

    tr = load_split(args.data, "train")
    if args.exclude_ds:
        keep = ~np.isin(tr["dataset"], args.exclude_ds.split(","))
        tr = {k: v[keep] for k, v in tr.items()}
        print(f"held out {args.exclude_ds}: {int((~keep).sum())} windows removed", flush=True)
    if args.n_train and args.n_train < len(tr["signal"]):
        keep = np.sort(np.random.default_rng(args.seed).permutation(len(tr["signal"]))[:args.n_train])
        tr = {k: v[keep] for k, v in tr.items()}
    if args.coarsen > 0:
        rng_c = np.random.default_rng(args.seed + 1)
        tr["text"] = np.array([coarsen_text(t) if rng_c.random() < args.coarsen else t for t in tr["text"]],
                              dtype=object)
    X = preprocess(tr["signal"])
    N = len(X)
    w = dataset_balanced_weights(tr["dataset"])

    if args.mode in ("propalign", "regress"):
        masks, present = build_targets(tr["text"])
        cov = {a: int(present[a].sum()) for a in ATTR_NAMES}
        print("proposition coverage (train):", cov, flush=True)
        model = PropAlignModel() if args.mode == "propalign" else RegressModel()
        if args.mode == "regress":
            reg_t, reg_ok = regression_targets(masks, present)
            from core import REG_KEYS
            with torch.no_grad():
                for i, k in enumerate(REG_KEYS):
                    v = reg_t[k][reg_ok[k]]
                    if len(v):
                        model.mu[i], model.sd[i] = float(v.mean()), float(v.std() + 1e-3)
        has_any = np.stack([present[a] for a in ATTR_NAMES], 1).any(1)
        w = w * has_any
    elif args.mode == "clip":
        T = text_embeddings(tr["text"], os.path.join(args.data, "train_text_emb.npy"))
        _, text_id = np.unique(np.asarray(tr["text"], dtype=str), return_inverse=True)
        model = ClipModel(T.shape[1])
    else:
        qas = [parse_qa(q) for q in tr["qa"]]
        Y = {c: np.array([SCHEMA[c]["answers"].index(q[c]) if c in q else -100 for q in qas]) for c in QA_CATS}
        model = SupModel()
        has_any = np.stack([Y[c] >= 0 for c in QA_CATS], 1).any(1)
        w = w * has_any

    n_params = sum(p.numel() for p in model.parameters())
    print(f"mode={args.mode} N={N} params={n_params/1e6:.2f}M", flush=True)
    steps = args.steps_per_epoch or int(np.ceil(N / args.bs))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps * args.epochs, pct_start=0.1)
    probs = torch.tensor(w / w.sum(), dtype=torch.double)

    log = []
    for ep in range(args.epochs):
        model.train()
        t0, run = time.time(), []
        idx_all = torch.multinomial(probs, steps * args.bs, replacement=True).numpy()
        for s in range(steps):
            idx = idx_all[s * args.bs:(s + 1) * args.bs]
            x = augment(torch.from_numpy(X[idx]))
            if args.mode == "propalign":
                out = model(x)
                loss, _ = propalign_loss(out, {a: torch.from_numpy(masks[a][idx]) for a in ATTR_NAMES},
                                         {a: torch.from_numpy(present[a][idx]) for a in ATTR_NAMES},
                                         crps_w=args.crps_w)
            elif args.mode == "regress":
                out = model(x)
                loss = regression_loss(out, {k: torch.from_numpy(v[idx]) for k, v in reg_t.items()},
                                       {k: torch.from_numpy(v[idx]) for k, v in reg_ok.items()},
                                       {a: torch.from_numpy(masks[a][idx]) for a in CAT_ATTRS},
                                       {a: torch.from_numpy(present[a][idx]) for a in CAT_ATTRS})
            elif args.mode == "clip":
                zp = model.embed_ppg(x)
                zt = model.embed_text(torch.from_numpy(T[idx]))
                logits = model.logit_scale.exp().clamp(max=100) * zp @ zt.T
                tid = torch.from_numpy(text_id[idx])
                pos = (tid[:, None] == tid[None, :]).float()          # identical texts are positives
                tgt = pos / pos.sum(1, keepdim=True)
                loss = 0.5 * (-(tgt * logits.log_softmax(1)).sum(1).mean()
                              - (tgt * logits.log_softmax(0)).sum(0).mean())
            else:
                out = model(x)
                loss = 0.0
                for c in QA_CATS:
                    y = torch.from_numpy(Y[c][idx])
                    if (y >= 0).any():
                        loss = loss + F.cross_entropy(out[c], y, ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            run.append(float(loss))
            if s % 100 == 0:
                print(f"  ep{ep} step{s}/{steps} loss={np.mean(run[-100:]):.4f}", flush=True)
        log.append({"epoch": ep, "loss": float(np.mean(run)), "sec": time.time() - t0})
        print(f"epoch {ep}: loss={log[-1]['loss']:.4f} ({log[-1]['sec']:.0f}s)", flush=True)
        torch.save(model.state_dict(), os.path.join(args.out, f"{args.mode}{args.tag}.pt"))
    json.dump(log, open(os.path.join(args.out, f"{args.mode}{args.tag}_trainlog.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
