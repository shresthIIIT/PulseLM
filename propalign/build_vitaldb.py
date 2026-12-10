"""Stand-in for PulseLM while its gate is closed: build a PulseLM-format subset
(10 s, 125 Hz PPG + free-text description + QA) from the public, ungated
`GlucoseDao/ppg-windows` VitalDB windows (subject-level train/val/test).

Ground truth comes from *other* sensors than the PPG: monitor HR and SpO2, arterial-line
or cuff blood pressure, ECG-derived SDNN/RMSSD, and the case table (age, sex, BMI,
ASA, department, operation, pre-op hypertension).

Descriptions imitate PulseLM's VitalDB text with several templates and random
field omission. Category words ("tachycardia", "hypertension stage1") appear
in only some HR/BP texts, as in PulseLM; HRV and SpO2 texts carry numbers only.
QA answers use the PulseLM categories.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from proplang import HRV_CUTS

REPO = "GlucoseDao/ppg-windows"
SHARDS = {"train": ["train-00000-of-00021", "train-00001-of-00021"],
          "validation": ["validation-00000-of-00005"], "test": ["test-00000-of-00005"]}


def hr_cat(h):
    return "bradycardia" if h < 60 else "tachycardia" if h > 100 else "normal"


def bp_cat(s, d):
    if s > 180 or d > 120:
        return "hypertensive_crisis"
    if s >= 140 or d >= 90:
        return "hypertension_stage2"
    if s >= 130 or d >= 80:
        return "hypertension_stage1"
    if s >= 120:
        return "elevated"
    return "normal"


def three(v, lo, hi):
    return "low" if v < lo else "high" if v > hi else "normal"


def describe(r, rng):
    keep = lambda p=0.7: rng.random() < p
    tag = rng.random() < 0.5
    parts = []
    style = rng.integers(3)
    sex = {"M": "male", "F": "female"}.get(r.sex, None)
    if style == 0:  # PulseLM VitalDB style
        if keep() and not np.isnan(r.age):
            parts.append(f"A {r.age:.1f}-year-old {'m' if r.sex == 'M' else 'f'} patient.")
        if keep(0.5) and not np.isnan(r.bmi):
            parts.append(f"height {r.height:.1f}cm, weight {r.weight:.1f}kg (BMI: {r.bmi:.1f}).")
        if keep(0.5):
            parts.append(f"from {r.department} department. undergoing {r.optype}. ASA physical status {r.asa:.0f}.")
        if keep() and not np.isnan(r.sbp):
            parts.append(f"Blood pressure: {r.sbp:.0f}/{r.dbp:.0f} mmHg" + (f" ({bp_cat(r.sbp, r.dbp).replace('_', ' ')})." if tag else "."))
        if keep() and not np.isnan(r.hr):
            parts.append(f"heart rate: {r.hr:.0f} bpm" + (f" ({hr_cat(r.hr)})." if tag else "."))
        if keep() and not np.isnan(r.sdnn_ms):
            parts.append(f"HRV metrics: MeanNN={r.rr_ms:.1f}ms, SDNN={r.sdnn_ms:.1f}ms, RMSSD={r.rmssd_ms:.1f}ms.")
        if keep(0.5) and not np.isnan(r.spo2):
            parts.append(f"SpO2: {r.spo2:.0f}%.")
        if r.preop_htn == 1 and keep(0.5):
            parts.append("medical history: hypertension.")
    elif style == 1:  # terse monitor read-out
        f = []
        if keep() and not np.isnan(r.hr):
            f.append(f"HR {r.hr:.0f} bpm")
        if keep() and not np.isnan(r.spo2):
            f.append(f"SpO2 {r.spo2:.0f}%")
        if keep() and not np.isnan(r.sbp):
            f.append(f"BP {r.sbp:.0f}/{r.dbp:.0f} mmHg")
        if keep() and not np.isnan(r.sdnn_ms):
            f.append(f"SDNN {r.sdnn_ms:.1f} ms, RMSSD {r.rmssd_ms:.1f} ms")
        parts.append("Intra-operative monitor: " + ", ".join(f) + "." if f else "Intra-operative finger PPG.")
        if keep(0.5) and sex and not np.isnan(r.age):
            parts.append(f"Patient: {sex}, {r.age:.0f} years old.")
    else:  # narrative
        parts.append("This finger PPG segment was recorded during surgery.")
        if keep() and not np.isnan(r.hr):
            parts.append(f"The patient's heart rate is {r.hr:.0f} bpm" + (f", i.e. {hr_cat(r.hr)}." if tag else "."))
        if keep() and not np.isnan(r.sbp):
            parts.append(f"Systolic blood pressure is {r.sbp:.0f} mmHg and diastolic blood pressure is {r.dbp:.0f} mmHg.")
        if keep() and not np.isnan(r.sdnn_ms):
            parts.append(f"SDNN is {r.sdnn_ms:.1f} ms and RMSSD is {r.rmssd_ms:.1f} ms.")
        if keep() and not np.isnan(r.spo2):
            parts.append(f"Oxygen saturation is {r.spo2:.0f}%.")
        if keep(0.5) and sex and not np.isnan(r.age):
            parts.append(f"The subject is a {r.age:.0f}-year-old {sex}.")
    return " ".join(parts)


def qa(r):
    q = {}
    if not np.isnan(r.hr):
        q["heart_rate_category"] = {"question": "What is the heart rate category for this PPG segment?", "answer": hr_cat(r.hr)}
    if not np.isnan(r.sbp) and not np.isnan(r.dbp):
        q["blood_pressure_category"] = {"question": "What is the blood pressure category for this sample?", "answer": bp_cat(r.sbp, r.dbp)}
    if not np.isnan(r.sdnn_ms):
        q["hrv_sdnn_category"] = {"question": "What is the HRV SDNN category for this segment?", "answer": three(r.sdnn_ms, *HRV_CUTS["sdnn"])}
        q["hrv_rmssd_category"] = {"question": "What is the HRV RMSSD category for this segment?", "answer": three(r.rmssd_ms, *HRV_CUTS["rmssd"])}
    if not np.isnan(r.spo2):
        q["spo2_category"] = {"question": "What is the SpO2 category for this segment?", "answer": "normal" if r.spo2 >= 95 else "abnormal"}
    return json.dumps(q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/user/data/vitaldb_subset")
    ap.add_argument("--raw", default="/home/user/data/pw")
    ap.add_argument("--max_eval", type=int, default=15000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(0)
    subj = pd.read_parquet(hf_hub_download(REPO, "vitaldb/subjects.parquet", repo_type="dataset", local_dir=args.raw))
    subj["subject"] = subj["subject"].astype(str)
    for split, shards in SHARDS.items():
        df = pd.concat([pd.read_parquet(hf_hub_download(REPO, f"vitaldb/125hz/{s}.parquet", repo_type="dataset",
                                                        local_dir=args.raw)) for s in shards], ignore_index=True)
        df["subject"] = df["subject"].astype(str)
        df = df.merge(subj.drop(columns=["split"]), on="subject", how="left")
        if split != "train" and len(df) > args.max_eval:
            df = df.iloc[np.sort(rng.permutation(len(df))[:args.max_eval])]
        sig = np.stack(df["signal"].to_numpy()).astype(np.float32)
        if split == "train":
            off = rng.integers(0, 3750 - 1250, len(df))
            sig = np.stack([s[o:o + 1250] for s, o in zip(sig, off)])
        else:
            sig = sig[:, 1250:2500]
        texts = [describe(r, rng) for r in df.itertuples()]
        qas = [qa(r) for r in df.itertuples()]
        np.savez_compressed(os.path.join(args.out, f"{split}.npz"), signal=sig.astype(np.float16),
                            text=np.array(texts, dtype=object), qa=np.array(qas, dtype=object),
                            dataset=np.array(["vitaldb"] * len(df)), subject=df["subject"].to_numpy())
        print(f"{split}: {len(df)} windows, {df.subject.nunique()} subjects")
        for t in texts[:3]:
            print("   ", t)


if __name__ == "__main__":
    main()
