# PropAlign results on the public VitalDB stand-in

PulseLM itself was not reachable: its gated-access approval had not been granted to the account when this ran.
These results come from a PulseLM-format stand-in built from the public **GlucoseDao/ppg-windows** VitalDB windows
by `build_vitaldb.py`:
- 10 s, 125 Hz finger PPG
- train 80,000 windows from 1,395 subjects; validation 15,000 from 618; **test 15,000 from 597 unseen subjects**
- labels come from other sensors, not the PPG: monitor HR and SpO2, arterial-line or cuff BP, ECG-derived SDNN/RMSSD, and the case table
- PulseLM-style descriptions with three templates and random field omission
- QA uses 5 PulseLM categories (58,433 test questions)

All models use the same 1-D ResNet (~2 M parameters), trained for 6 epochs on CPU with a single seed.

## A. Zero-shot clinical QA

Balanced accuracy (macro-F1 is in `results_vitaldb/results_macroF1.md`).

| category | chance | majority* | CLIP zero-shot | **PropAlign zero-shot** | PropAlign 10-shot cut-points* | supervised CE* |
|---|---|---|---|---|---|---|
| heart rate | 0.332 | 0.333 | 0.832 | **0.939** | 0.910 | 0.927 |
| blood pressure (5 AHA stages) | 0.199 | 0.200 | 0.226 | **0.269** | 0.269 | 0.276 |
| HRV SDNN | 0.288 | 0.333 | 0.256 | **0.497** | 0.759 | 0.471 |
| HRV RMSSD | 0.360 | 0.333 | 0.376 | **0.441** | 0.661 | 0.499 |
| SpO2 normal/abnormal | 0.508 | 0.500 | **0.588** | 0.506 | 0.593 | 0.540 |
| **mean balanced accuracy** | 0.337 | 0.340 | 0.456 | **0.530** | 0.638 | 0.543 |
| mean macro-F1 | 0.254 | 0.302 | 0.319 | **0.531** | 0.507 | 0.558 |
| mean accuracy | 0.345 | 0.773 | 0.420 | **0.851** | 0.775 | 0.850 |

\* These methods use labels. CLIP and PropAlign zero-shot are trained on the same text; neither sees QA labels or answer names.

- PropAlign zero-shot beats CLIP-style zero-shot on mean balanced accuracy (0.530 vs 0.456), mean macro-F1 (0.531 vs 0.319) and accuracy (0.851 vs 0.420).
- It comes close to the supervised model (macro-F1 0.531 vs 0.558; accuracy 0.851 vs 0.850) without using a single label.
- Re-fitting only the thresholds from 10 labelled examples per class gives the best balanced accuracy (0.638), especially on the imbalanced HRV classes. It costs accuracy (0.775), because the thresholds are chosen to balance classes rather than maximize accuracy.
- **Where it fails:**
  - SpO2: the zero-shot model never predicts the rare hypoxemia class (86 of 14,983). Its SpO2 estimate is no better than predicting the mean. This fits the physics: one green/IR PPG channel without a red channel carries little oxygen-saturation information.
  - Blood pressure: 5-stage staging from 10 s of PPG stays hard for every method, all at 0.23–0.28 balanced accuracy.

## B. Concept accuracy and conformal intervals (test, 90 % target)

The reference baseline predicts the training mean for every window.

| attribute | n | MAE of posterior median | MAE predicting the mean | coverage | mean width |
|---|---|---|---|---|---|
| HR (bpm) | 10,885 | **1.39** | 11.23 | 0.954 | 6.7 |
| SDNN (ms) | 4,613 | **6.33** | 10.00 | 0.917 | 26.9 |
| RMSSD (ms) | 4,263 | **6.77** | 9.83 | 0.910 | 26.6 |
| age (y) | 8,618 | **9.16** | 11.90 | 0.955 | 44.2 |
| BMI | 2,576 | 2.67 | 2.76 | 0.927 | 12.9 |
| SpO2 (%) | 9,593 | 0.74 | 0.75 | 1.000 | 26.2 (uninformative) |
| SBP / DBP (mmHg) | 10,176 | **14.0 / 8.4** | 17.2 / 10.1 | – | – |

Conformal coverage meets the 90 % target for every attribute (0.91–0.95). It is slightly conservative because the bins are discrete.

## C. New compositional queries, zero-shot

These questions were never trained or asked before; each one is compiled from its text at test time.

| query | n | positive rate | PropAlign AUROC | CLIP AUROC |
|---|---|---|---|---|
| HR > 90 and SDNN < 30 | 3,677 | 13.0 % | **0.995** | 0.977 |
| HR < 70 and RMSSD > 40 | 3,392 | 3.7 % | **0.941** | 0.452 |
| SBP ≥ 130 and HR > 80 | 7,406 | 8.8 % | **0.937** | 0.808 |

CLIP scores below chance on the query containing "RMSSD > 40" (AUROC 0.452). Sentence embeddings do not represent numeric comparisons; PropAlign handles them by construction.

## D. Explanations

`results_vitaldb/explanations/` holds one figure and one rationale per question type. Each figure shows the waveform with its top-15 % saliency regions and the attribute posterior, shaded by answer region. Example:

```
Q[hrv_sdnn_category] -> answer 'low' (P=0.91); definition: SDNN < 20
  evidence: sdnn median 8.2 ms, 90% interval [3.7, 22.6]
  all options: low=0.91, normal=0.09, high=0.00
```

The answer is computed from that same posterior, so the explanation is exactly the reason for the answer and cannot contradict it.

## Caveats

- One source dataset (surgical patients), one seed, and short CPU training. No confidence intervals across runs.
- The labels and the texts come from the same measurements, as in PulseLM, so "zero-shot" means the CLIP sense: no labels or answer names.
- The HRV thresholds used to build the labels are the same ones PropAlign compiles. HR, BP and SpO2 use standard clinical definitions. With PulseLM's own label definitions the zero-shot HRV scores could differ; the 10-shot variant is meant to absorb such a mismatch.
- These numbers should not be compared with the PulseLM paper. That needs `run_all.sh` on PulseLM once access is granted.
