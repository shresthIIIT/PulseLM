# PropAlign: PPG–language alignment through measurable propositions

A new approach to **multimodal PPG–language alignment**, **zero-shot physiological classification**
and **explainable health monitoring**, built on the PulseLM data.

## Idea
PulseLM's descriptions are full of *measurable* language ("Heart rate: 110 bpm", "SDNN=9.3ms",
"no atrial fibrillation", "AHI < 5", "acceptable quality"). CLIP-style alignment squeezes that
text into one embedding vector, where numbers and negations are poorly represented. PropAlign
treats language as **a set of constraints on physiological quantities** instead.

1. **Text → propositions** (`proplang.parse_text`). Each clause compiles to a set over a discretized
   attribute support. Exact values become narrow intervals, vague words become wide intervals
   ("tachycardia" → HR>100), and negations become complements ("no AF" → rhythm ∈ {sinus, PVC, PAC, VT, SVT}).
   Blood pressure is one **joint** 2-D (SBP×DBP) attribute.
2. **PPG → posteriors.** A 1-D ResNet outputs one discretized posterior per attribute
   (HR, SBP×DBP, SDNN, RMSSD, pNN50, respiratory rate, SpO2, age, BMI, rhythm, quality, AHI class,
   affective state, sex).
3. **Set-censored likelihood.** Training maximizes log P(attribute ∈ set | PPG), plus an
   interval-censored CRPS that keeps numeric posteriors ordinal. The 16 source datasets each describe
   different attributes; missing ones simply add no term.
   **No QA labels and no answer names are used.**
4. **Zero-shot QA by compiling definitions** (`compile_category`). Each answer option becomes a region
   of attribute space taken from a published clinical definition (AHA BP staging over the *joint*
   SBP×DBP grid, HR 60/100, RR 12/20, SpO2 95%, AASM AHI). The answer is the option with the most
   posterior mass in its region.
5. **Open compositional queries** with no retraining (`compile_query`), e.g. "HR > 90 and SDNN < 30".
6. **Faithful explanations.** The answer *is* a function of the attribute posterior, so the stated
   evidence (median, interval, margin to the threshold) is exactly what produced it. Distributional
   conformal calibration gives coverage-guaranteed concept intervals, and gradient×input saliency shows
   which beats drive each concept.
7. **Few-shot variant.** Only the ordinal cut-points are re-fit, from k labelled examples per class.

Baselines in the same pipeline: CLIP-style PPG–text contrastive zero-shot (frozen MiniLM text
encoder, multi-positive InfoNCE), majority class, chance, and a supervised cross-entropy upper bound.
All use the same encoder.

## Files
| file | role |
|---|---|
| `proplang.py` | attribute space, text→proposition compiler, definition/query compilers |
| `core.py` | data, encoder, PropAlign heads, set-censored NLL + censored CRPS |
| `build_pulselm.py` | builds the source-capped PulseLM v2 subset (official subject-disjoint splits) from local parquet shards → `.npz` |
| `prepare_data.py` | (older) streams a stratified subset from the Hugging Face hub |
| `train.py --mode {propalign,clip,supervised}` | training |
| `evaluate.py` | zero-shot QA, k-shot cut-points, concept MAE, conformal coverage, compositional-query AUROC |
| `explain.py` | per-sample rationale + saliency/posterior figures |
| `run_pulselm.sh` | full PulseLM run queue: main models, wearable hold-out, ablations |
| `../paper/scripts/analysis_pulselm.py` | every number and result figure of the paper (PulseLM) |
| `../paper/scripts/compiler_coverage.py` | compiler coverage / agreement audit on PulseLM test texts |

## Caveat
PulseLM's QA labels are derived from the same metadata as its text. "Zero-shot" here therefore means
the same thing as in CLIP: no category labels or names are used in training, but the paired text is.
The CLIP baseline sees exactly the same text.

## Reproducing the PulseLM results
```bash
# 1. download PulseLM v2 (gated: accept the licence on Hugging Face first) to /home/user/data/pulselm/PulseLM/v2
python build_pulselm.py --root /home/user/data/pulselm/PulseLM/v2 --out /home/user/data/pulselm_subset
bash run_pulselm.sh                     # ~5 h on 4 CPU cores
cd ../paper/scripts
python analysis_pulselm.py /home/user/data/pulselm_subset ../../propalign/runs_pulselm ../figures ../results_pulselm.json
python make_tables.py ../results_pulselm.json ../results_coverage.json ../main.tex
```
