#!/usr/bin/env bash
# Full PropAlign experiment on a CPU-sized PulseLM subset.
# Needs a Hugging Face token whose account has accepted the PulseLM terms
# (export HF_TOKEN=... ; in this cloud environment the proxy injects it).
set -euo pipefail
cd "$(dirname "$0")"
DATA=${DATA:-/home/user/data/pulselm_subset}
RUNS=${RUNS:-$(pwd)/runs}
python3 prepare_data.py --out "$DATA" --max_per_ds_train 12000 --max_per_ds_eval 3000
for m in propalign clip supervised; do
  python3 train.py --mode $m --data "$DATA" --out "$RUNS" --epochs ${EPOCHS:-8}
done
python3 evaluate.py --data "$DATA" --runs "$RUNS" --k 10
python3 explain.py --data "$DATA" --runs "$RUNS" --n 8
