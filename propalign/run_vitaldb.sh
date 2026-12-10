#!/usr/bin/env bash
# Reproduces RESULTS.md: PropAlign vs baselines on the public VitalDB stand-in
# (GlucoseDao/ppg-windows, ungated). CPU only, ~1 h on 4 cores.
set -euo pipefail
cd "$(dirname "$0")"
DATA=${DATA:-/home/user/data/vitaldb_subset}
RUNS=${RUNS:-$(pwd)/runs_vitaldb}
python3 build_vitaldb.py --out "$DATA"
for m in propalign clip supervised; do
  python3 train.py --mode $m --data "$DATA" --out "$RUNS" --epochs ${EPOCHS:-6}
done
python3 evaluate.py --data "$DATA" --runs "$RUNS" --k 10
python3 explain.py --data "$DATA" --runs "$RUNS" --n 6
