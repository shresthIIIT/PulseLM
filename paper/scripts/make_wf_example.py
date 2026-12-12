"""Pick one PulseLM test window with stated HR, BP and SDNN and cache its posteriors for the
workflow figure.  usage: python make_wf_example.py <data_dir> <propalign.pt> <out.npz>"""
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/user/pulselm/propalign")
from core import PropAlignModel, build_targets, load_split, preprocess  # noqa: E402
from proplang import NUM_ATTRS, bp_stage_masks  # noqa: E402

torch.set_num_threads(1)
D, CK, OUT = sys.argv[1:4]
te = load_split(D, "test")
m, p = build_targets(te["text"])
ok = np.where(p["hr"] & p["bp"] & p["sdnn"] & (m["hr"].sum(1) <= 2) & (m["bp"].sum(1) <= 4))[0][:600]
model = PropAlignModel(); model.load_state_dict(torch.load(CK)); model.eval()
with torch.no_grad():
    out = {k: v.softmax(-1).numpy() for k, v in model(torch.from_numpy(preprocess(te["signal"][ok]))).items()}
hrv = (m["hr"][ok] * NUM_ATTRS["hr"].centers).sum(1) / m["hr"][ok].sum(1)
pe = (out["hr"] * NUM_ATTRS["hr"].centers).sum(1)
ST = bp_stage_masks(); names = list(ST)
pst = np.stack([(out["bp"] * ST[n]).sum(1) for n in names], 1)                 # posterior stage probabilities
tst = np.stack([(m["bp"][ok] & ST[n]).any(1) for n in names], 1)              # stage(s) consistent with the text
good = tst[np.arange(len(ok)), pst.argmax(1)] & (pst.max(1) > 0.6) & (tst.sum(1) == 1)
cand = [j for j in range(len(ok)) if abs(pe[j] - hrv[j]) < 3 and 85 < hrv[j] < 115 and good[j]]
j = cand[0] if cand else 0
i = ok[j]
print(i, te["dataset"][i], te["text"][i])
np.savez(OUT, sig=te["signal"][i].astype(np.float32), text=te["text"][i], m_hr=m["hr"][i], m_bp=m["bp"][i],
         m_sdnn=m["sdnn"][i], **{k: v[j] for k, v in out.items()})
