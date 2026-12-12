"""Build a source-capped PulseLM subset from the downloaded parquet shards (PulseLM v2).

Uses PulseLM's own subject-disjoint train/validation/test splits and keeps, per source dataset,
at most --cap_train / --cap_val / --cap_test windows (all windows for small sources). Stores
signal (float16, 1250 samples @125 Hz), text, qa, dataset and a subject key (for cluster bootstrap).

usage: python build_pulselm.py --root /home/user/data/pulselm/PulseLM/v2 --out /home/user/data/pulselm_subset
"""
import argparse
import glob
import os

import numpy as np
import pyarrow.parquet as pq

SUBJ_COLS = ["subject_id", "subjectid", "patient", "caseid", "source"]


def subject_key(ds, col, v):
    v = str(v).strip()
    if ds == "uqvitalsigns":           # 'case02_uq_vsd_..._t0_1000' -> case02
        v = v.split("_")[0]
    return f"{ds}:{v}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/user/data/pulselm/PulseLM/v2")
    ap.add_argument("--out", default="/home/user/data/pulselm_subset")
    ap.add_argument("--cap_train", type=int, default=15000)
    ap.add_argument("--cap_val", type=int, default=2000)
    ap.add_argument("--cap_test", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    caps = {"train": args.cap_train, "validation": args.cap_val, "test": args.cap_test}
    for split, cap in caps.items():
        S, T, Q, D, J = [], [], [], [], []
        for d in sorted(glob.glob(os.path.join(args.root, "*"))):
            ds = os.path.basename(d)
            shards = sorted(glob.glob(os.path.join(d, f"{split}-*.parquet")))
            n_rows = [pq.ParquetFile(f).metadata.num_rows for f in shards]
            total = sum(n_rows)
            if total == 0:
                continue
            pick = np.sort(rng.permutation(total)[:cap])
            off = 0
            for f, n in zip(shards, n_rows):
                loc = pick[(pick >= off) & (pick < off + n)] - off
                off += n
                if len(loc) == 0:
                    continue
                names = pq.ParquetFile(f).schema_arrow.names
                scol = next((c for c in SUBJ_COLS if c in names), None)
                cols = ["signal", "text", "qa"] + ([scol] if scol else [])
                tb = pq.read_table(f, columns=cols).take(loc)
                sig = tb.column("signal").to_pylist()
                txt = tb.column("text").to_pylist()
                qa = tb.column("qa").to_pylist()
                sub = tb.column(scol).to_pylist() if scol else [f"row{i}" for i in loc]
                for s, t, q, j, i in zip(sig, txt, qa, sub, loc):
                    s = np.asarray(s, dtype=np.float32).reshape(-1)
                    if len(s) != 1250 or not np.isfinite(s).all() or s.std() < 1e-8:
                        continue
                    S.append(s.astype(np.float16)); T.append(t or ""); Q.append(q or "{}"); D.append(ds)
                    J.append(subject_key(ds, scol, j) if scol else f"{ds}:unknown_{i // 500}")
                del tb, sig
            print(f"[{split}] {ds:14s} {sum(1 for x in D if x == ds):6d} / {total}", flush=True)
        np.savez(os.path.join(args.out, f"{split}.npz"), signal=np.stack(S), text=np.array(T, dtype=object),
                 qa=np.array(Q, dtype=object), dataset=np.array(D), subject=np.array(J))
        print(f"saved {split}: {len(S)} windows, {len(set(J))} subjects", flush=True)


if __name__ == "__main__":
    main()
