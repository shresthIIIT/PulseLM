"""Download a CPU-sized, stratified subset of PulseLM and cache it as .npz.

For every source dataset we take (up to) one parquet shard per split and
sub-sample at most --max_per_ds_train / --max_per_ds_eval segments.
Text, QA and signals are stored; nothing else is pre-computed.

The dataset is gated: export HF_TOKEN (or log in) with an account that has
accepted the dataset terms on huggingface.co.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

REPO = "Manhph2211/PulseLM"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/user/data/pulselm_subset")
    ap.add_argument("--raw", default="/home/user/data/raw")
    ap.add_argument("--max_per_ds_train", type=int, default=12000)
    ap.add_argument("--max_per_ds_eval", type=int, default=3000)
    ap.add_argument("--max_shards", type=int, default=1)
    ap.add_argument("--datasets", default="")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    files = [s.rfilename for s in HfApi().dataset_info(REPO).siblings if s.rfilename.endswith(".parquet")]
    by = {}
    for f in files:
        _, _, ds, fn = f.split("/")
        split = fn.split("-")[0]
        by.setdefault((ds, split), []).append(f)
    names = sorted({k[0] for k in by})
    if args.datasets:
        names = [n for n in names if n in args.datasets.split(",")]

    for split in ["train", "validation", "test"]:
        sigs, texts, qas, dsn = [], [], [], []
        cap = args.max_per_ds_train if split == "train" else args.max_per_ds_eval
        for ds in names:
            shards = sorted(by.get((ds, split), []))[: args.max_shards]
            frames = []
            for f in shards:
                p = hf_hub_download(REPO, f, repo_type="dataset", local_dir=args.raw)
                frames.append(pd.read_parquet(p, columns=["signal", "text", "qa"]))
            if not frames:
                continue
            df = pd.concat(frames, ignore_index=True)
            idx = rng.permutation(len(df))[:cap]
            df = df.iloc[np.sort(idx)]
            for _, r in df.iterrows():
                s = np.asarray(r["signal"], dtype=np.float32).reshape(-1)
                if len(s) != 1250 or not np.isfinite(s).all():
                    continue
                qa = r["qa"]
                if not isinstance(qa, str):
                    qa = json.dumps(qa, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
                sigs.append(s.astype(np.float16))
                texts.append(r["text"] if isinstance(r["text"], str) else "")
                qas.append(qa)
                dsn.append(ds)
            print(f"[{split}] {ds}: {len(df)} rows", flush=True)
            # free disk: raw shards are not needed after sub-sampling
            for f in shards:
                try:
                    os.remove(os.path.join(args.raw, f))
                except OSError:
                    pass
        np.savez_compressed(os.path.join(args.out, f"{split}.npz"), signal=np.stack(sigs),
                            text=np.array(texts, dtype=object), qa=np.array(qas, dtype=object),
                            dataset=np.array(dsn))
        print(f"saved {split}: {len(sigs)} segments")


if __name__ == "__main__":
    main()
