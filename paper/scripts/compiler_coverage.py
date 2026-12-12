"""Compiler coverage on real PulseLM descriptions (test split).
For each QA category: coverage = share of items whose text yields a proposition on the attribute the
category is defined over; agreement = share of covered items whose proposition lies entirely inside the
region of the official answer (i.e. the text, compiled, implies the benchmark label).
usage: python compiler_coverage.py <pulselm_v2_dir> <out_json> [old_proplang.py]"""
import glob
import importlib.util
import json
import sys
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, "/home/user/pulselm/propalign")
from core import parse_qa  # noqa: E402


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


def run(PL, root, cap=2000):
    cov, agr, n = defaultdict(int), defaultdict(int), defaultdict(int)
    for d in sorted(glob.glob(root + "/*")):
        for f in sorted(glob.glob(d + "/test-*.parquet")):
            t = pq.read_table(f, columns=["text", "qa"]).to_pandas()
            t = t.sample(min(cap, len(t)), random_state=0)
            for tx, qa in zip(t.text, t.qa):
                props = {p.attr: p.mask for p in PL.parse_text(tx or "")}
                for c, ans in parse_qa(qa).items():
                    comp = PL.compile_category(c)
                    if comp is None:
                        continue
                    attr, masks, _ = comp
                    n[c] += 1
                    if attr in props:
                        cov[c] += 1
                        m = props[attr]
                        inside = [o for o, mk in masks.items() if not (m & ~mk).any()]
                        agr[c] += int(inside == [ans] or (len(inside) == 1 and inside[0] == ans))
    return {c: {"n": n[c], "coverage": cov[c] / n[c], "agreement": agr[c] / max(cov[c], 1)} for c in sorted(n)}


root, out = sys.argv[1], sys.argv[2]
R = {"new": run(load("/home/user/pulselm/propalign/proplang.py", "pl_new"), root)}
if len(sys.argv) > 3:
    R["old"] = run(load(sys.argv[3], "pl_old"), root)
json.dump(R, open(out, "w"), indent=1)
for c in R["new"]:
    o = R.get("old", {}).get(c, {})
    print(f"{c:24s} n={R['new'][c]['n']:5d}  coverage {o.get('coverage', float('nan')):.2f} -> {R['new'][c]['coverage']:.2f}"
          f"   agreement {o.get('agreement', float('nan')):.2f} -> {R['new'][c]['agreement']:.2f}")
