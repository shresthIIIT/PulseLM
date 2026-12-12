"""
PropAlign — "language as measurable propositions" for PPG.

This module defines
  1. a discretised *physiological attribute space* (numeric attributes with bin
     edges, one joint 2-D attribute for blood pressure, categorical attributes),
  2. a TEXT -> PROPOSITION compiler: every clause in a free-text description is
     turned into a *set-valued constraint* on one attribute
     (e.g. "Heart rate: 78 bpm" -> HR in [77.5, 78.5];
           "no atrial fibrillation" -> rhythm in {sinus,pvc,pac,vt,svt};
           "AHI < 5" -> sdb in {normal}),
  3. a CLASS-DEFINITION -> QUERY compiler used for zero-shot QA: every answer
     option of a clinical question is compiled into a subset (a boolean mask)
     of the attribute support, using published clinical definitions only
     (no labelled examples).

A proposition is represented as (attribute_name, mask) where mask is a boolean
vector over that attribute's discrete support.  Training maximises
log P(attribute in mask | PPG)  (interval/set-censored likelihood), so exact
numbers, vague qualifiers and negations all supervise the same posterior.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# --------------------------------------------------------------------------
# 1. Attribute space
# --------------------------------------------------------------------------
@dataclass
class NumAttr:
    name: str
    edges: np.ndarray          # bin edges, len = n_bins + 1
    unit: str = ""
    precision: float = 0.5     # half-width used when text reports a number

    @property
    def n(self) -> int:
        return len(self.edges) - 1

    @property
    def centers(self) -> np.ndarray:
        return 0.5 * (self.edges[:-1] + self.edges[1:])

    def interval_mask(self, lo: float = -np.inf, hi: float = np.inf,
                      lo_closed: bool = True, hi_closed: bool = False) -> np.ndarray:
        """Bins whose *centre* lies in the interval (bins overlapping a point
        value are always kept so the set is never empty)."""
        c = self.centers
        m = (c >= lo) if lo_closed else (c > lo)
        m &= (c <= hi) if hi_closed else (c < hi)
        if not m.any():                         # point / tiny interval
            mid = np.clip(0.5 * (max(lo, self.edges[0]) + min(hi, self.edges[-1])),
                          self.edges[0], self.edges[-1] - 1e-6)
            m[np.searchsorted(self.edges, mid, side="right") - 1] = True
        return m

    def value_mask(self, v: float) -> np.ndarray:
        """Bin that contains v (half-open bins, so guideline boundaries such as SBP 120 fall on the
        correct side), plus any finer bins lying entirely within the reporting precision."""
        m = (self.edges[:-1] >= v - self.precision) & (self.edges[1:] <= v + self.precision)
        m[int(np.clip(np.searchsorted(self.edges, v, side="right") - 1, 0, self.n - 1))] = True
        return m


@dataclass
class JointAttr:
    """2-D numeric attribute (used for systolic x diastolic blood pressure)."""
    name: str
    a: NumAttr
    b: NumAttr

    @property
    def n(self) -> int:
        return self.a.n * self.b.n

    def mask(self, ma: Optional[np.ndarray] = None, mb: Optional[np.ndarray] = None) -> np.ndarray:
        ma = np.ones(self.a.n, bool) if ma is None else ma
        mb = np.ones(self.b.n, bool) if mb is None else mb
        return (ma[:, None] & mb[None, :]).reshape(-1)

    def grid(self) -> Tuple[np.ndarray, np.ndarray]:
        A, B = np.meshgrid(self.a.centers, self.b.centers, indexing="ij")
        return A.reshape(-1), B.reshape(-1)


@dataclass
class CatAttr:
    name: str
    classes: List[str]

    @property
    def n(self) -> int:
        return len(self.classes)

    def mask(self, include: List[str]) -> np.ndarray:
        return np.array([c in include for c in self.classes])


def _lin(lo, hi, step):
    return np.arange(lo, hi + 1e-9, step, dtype=np.float64)


def _log(lo, hi, n):
    return np.exp(np.linspace(np.log(lo), np.log(hi), n + 1))


SBP = NumAttr("sbp", _lin(50, 230, 5), "mmHg", 2.5)
DBP = NumAttr("dbp", _lin(20, 140, 5), "mmHg", 2.5)

NUM_ATTRS: Dict[str, NumAttr] = {
    "hr":    NumAttr("hr", _lin(30, 200, 2), "bpm", 1.0),
    "sdnn":  NumAttr("sdnn", np.concatenate([[0.0], _log(2, 400, 47)]), "ms", 0.5),
    "rmssd": NumAttr("rmssd", np.concatenate([[0.0], _log(2, 400, 47)]), "ms", 0.5),
    "pnn50": NumAttr("pnn50", _lin(0, 100, 2.5), "%", 0.5),
    "resp":  NumAttr("resp", _lin(2, 62, 1.0), "br/min", 0.5),
    "spo2":  NumAttr("spo2", _lin(70, 101, 1), "%", 0.5),
    "age":   NumAttr("age", _lin(0, 100, 5), "y", 2.5),
    "bmi":   NumAttr("bmi", _lin(12, 52, 2), "kg/m2", 1.0),
}
BP = JointAttr("bp", SBP, DBP)

CAT_ATTRS: Dict[str, CatAttr] = {
    "rhythm":  CatAttr("rhythm", ["sinus_rhythm", "af", "pvc", "pac", "vt", "svt"]),
    "quality": CatAttr("quality", ["good", "noisy"]),
    "sdb":     CatAttr("sdb", ["normal", "mild", "moderate", "severe"]),
    "stress":  CatAttr("stress", ["baseline", "stress", "amusement", "meditation"]),
    "sex":     CatAttr("sex", ["male", "female"]),
}

ATTR_SIZES: Dict[str, int] = {**{k: v.n for k, v in NUM_ATTRS.items()},
                              "bp": BP.n, **{k: v.n for k, v in CAT_ATTRS.items()}}
ATTR_NAMES: List[str] = list(ATTR_SIZES.keys())


# --------------------------------------------------------------------------
# 2. Text -> propositions compiler
# --------------------------------------------------------------------------
NUM = r"(-?\d+(?:\.\d+)?)"


@dataclass
class Proposition:
    attr: str
    mask: np.ndarray
    source: str = ""            # clause that produced it (for explanations)


def _num_rules():
    """(regex, attribute, converter). First capture group is the value."""
    return [
        (rf"(?:heart rate|\bhr\b)\s*(?:is|:|=|of)?\s*{NUM}\s*(?:bpm|beats per minute)", "hr", float),
        (rf"(?:heart rate|pulse)[^.\d]{{0,60}}?{NUM}\s*(?:bpm|beats per minute|beats/min)", "hr", float),
        (rf"\bpulse rate\s*(?:is|:|=)?\s*{NUM}", "hr", float),
        (rf"(?:sdnn)\s*(?:is|:|=)?\s*{NUM}\s*ms", "sdnn", float),
        (rf"(?:rmssd)\s*(?:is|:|=)?\s*{NUM}\s*ms", "rmssd", float),
        (rf"(?:pnn50)\s*(?:is|:|=)?\s*{NUM}\s*%", "pnn50", float),
        (rf"(?:respiratory rate|respiration rate|breathing rate|\brr\b)\s*(?:is|:|=|of)?\s*{NUM}\s*(?:breaths|br|bpm|/min|rpm)", "resp", float),
        (rf"(?:spo2|oxygen saturation|sao2)\s*(?:is|:|=|of|level)?\s*{NUM}\s*%", "spo2", float),
        (rf"{NUM}[- ]?(?:year|yr)s?[- ]old", "age", float),
        (rf"\bage[d]?\s*(?:is|:|=)?\s*{NUM}", "age", float),
        (rf"bmi\s*(?:is|:|=)?\s*{NUM}", "bmi", float),
    ]


_NUM_RULES = [(re.compile(p, re.I), a, f) for p, a, f in _num_rules()]
_BP_RULE = re.compile(rf"(?:blood pressure|\bbp\b|abp)[^0-9]{{0,20}}{NUM}\s*/\s*{NUM}", re.I)
_CMP = (r"(greater than or equal to|equal to or (?:greater than|exceeding|above)|at least|greater than|exceeding|above|over|"
        r"less than or equal to|equal to or (?:less than|below)|at most|less than|below|under)?\s*")
_SBP_RULE = re.compile(rf"systolic(?: blood pressure| bp)?[^.\d]{{0,40}}?{_CMP}{NUM}\s*mmhg", re.I)
_DBP_RULE = re.compile(rf"diastolic(?: blood pressure| bp)?[^.\d]{{0,40}}?{_CMP}{NUM}\s*mmhg", re.I)


def _cmp_mask(A, op, v):
    """Interval mask for an optional comparative ('greater than or equal to 140')."""
    op = (op or "").lower()
    if op.startswith(("greater than or equal", "at least", "equal to or greater", "equal to or exceeding",
                      "equal to or above")):
        return A.interval_mask(v, np.inf, True)
    if op.startswith(("less than or equal", "equal to or less", "equal to or below")):
        return A.interval_mask(-np.inf, v, True, True)
    if op.startswith(("greater", "above", "over", "exceeding")):
        return A.interval_mask(v, np.inf, False)
    if op.startswith(("less than or equal", "at most")):
        return A.interval_mask(-np.inf, v, True, True)
    if op.startswith(("less", "below", "under")):
        return A.interval_mask(-np.inf, v)
    return A.value_mask(v)
_MEAN_RR = re.compile(rf"(?:mean rr interval|meannn|mean nn|mean rr)\s*(?:is|:|=)?\s*{NUM}\s*ms", re.I)
_AHI_NUM = re.compile(rf"\bahi\s*(?:is|:|=|of)?\s*{NUM}", re.I)


def _rhythm_props(t: str) -> List[Tuple[List[str], str]]:
    """Returns list of (allowed classes, matched text)."""
    out = []
    R = CAT_ATTRS["rhythm"].classes
    neg_af = re.search(r"(?:no|without|absence of|not|non)[- ](?:\w+ ){0,2}(?:atrial fibrillation|\baf\b|afib)", t)
    if neg_af:
        out.append(([c for c in R if c != "af"], neg_af.group(0)))
    elif m := re.search(r"atrial fibrillation|\bafib\b|\ba-?fib\b|\(af\)", t):
        out.append((["af"], m.group(0)))
    for pat, cls in [(r"premature ventricular|\bpvcs?\b", "pvc"),
                     (r"premature atrial|\bpacs?\b", "pac"),
                     (r"supraventricular tachycardia|\bsvt\b", "svt"),
                     (r"(?<!supra)ventricular tachycardia|\bvt\b", "vt")]:
        m = re.search(pat, t)
        if m and not re.search(r"(?:\bno|without|\bnon)[- ](?:" + pat + ")", t):
            out.append(([cls], m.group(0)))
    if (m := re.search(r"(?:normal )?sinus rhythm", t)) and not any(len(a) == 1 for a, _ in out):
        out.append((["sinus_rhythm"], m.group(0)))
    return out


def parse_text(text: str) -> List[Proposition]:
    """Compile a free-text PPG description into measurable propositions."""
    if not isinstance(text, str) or not text:
        return []
    t = text.lower()
    props: List[Proposition] = []
    seen = set()

    def add(attr, mask, src):
        if attr in seen or mask is None or not mask.any():
            return
        seen.add(attr)
        props.append(Proposition(attr, mask, src))

    # --- blood pressure (joint) -------------------------------------------
    sbp = dbp = None
    ma = mb = None
    if m := _BP_RULE.search(t):
        sbp, dbp = float(m.group(1)), float(m.group(2))
        src = m.group(0)
        if SBP.edges[0] <= sbp <= SBP.edges[-1] and DBP.edges[0] <= dbp <= DBP.edges[-1]:
            ma, mb = SBP.value_mask(sbp), DBP.value_mask(dbp)
    else:
        ms, md = _SBP_RULE.search(t), _DBP_RULE.search(t)
        src = ""
        if ms and SBP.edges[0] <= float(ms.group(2)) <= SBP.edges[-1]:
            ma, src = _cmp_mask(SBP, ms.group(1), float(ms.group(2))), ms.group(0)
        if md and DBP.edges[0] <= float(md.group(2)) <= DBP.edges[-1]:
            mb, src = _cmp_mask(DBP, md.group(1), float(md.group(2))), src + " " + md.group(0)
    if ma is not None or mb is not None:
        add("bp", BP.mask(ma, mb), src)

    # --- numeric attributes -----------------------------------------------
    for rx, attr, conv in _NUM_RULES:
        if attr in seen:
            continue
        if m := rx.search(t):
            v = conv(m.group(1))
            A = NUM_ATTRS[attr]
            if A.edges[0] <= v <= A.edges[-1]:
                add(attr, A.value_mask(v), m.group(0))
    # HR from mean RR / cardiac cycle when HR not given explicitly
    if "hr" not in seen:
        m = _MEAN_RR.search(t) or re.search(rf"cardiac cycle\s*(?:is|:)?\s*{NUM}\s*ms", t)
        if m:
            rr = float(m.group(1))
            if 250 < rr < 2000:
                add("hr", NUM_ATTRS["hr"].value_mask(60000.0 / rr), m.group(0))

    # --- qualitative numeric statements (vague language -> intervals) ------
    H = NUM_ATTRS["hr"]
    if "hr" not in seen:
        if m := re.search(r"tachycardi\w*", t):
            add("hr", H.interval_mask(100, np.inf), m.group(0))
        elif m := re.search(r"bradycardi\w*", t):
            add("hr", H.interval_mask(-np.inf, 60), m.group(0))
        elif m := re.search(r"heart rate[^.]{0,40}?\b(?:normal|within (?:the )?normal range)\b|normal heart rate", t):
            add("hr", H.interval_mask(60, 100, True, True), m.group(0))
    if "bp" not in seen:   # blood-pressure stage words -> joint SBP x DBP region
        stage_pats = [(r"hypertensive crisis", "hypertensive_crisis"),
                      (r"hypertension,? stage ?2|stage ?2 hypertension", "hypertension_stage2"),
                      (r"hypertension,? stage ?1|stage ?1 hypertension", "hypertension_stage1"),
                      (r"elevated blood pressure|blood pressure[^.]{0,30}?\belevated\b", "elevated"),
                      (r"normal blood pressure|blood pressure[^.]{0,30}?\bnormal\b", "normal")]
        for pat, stage in stage_pats:
            if m := re.search(pat, t):
                add("bp", bp_stage_masks()[stage], m.group(0))
                break
    S = NUM_ATTRS["spo2"]
    if "spo2" not in seen:
        if m := re.search(r"(severe|moderate|mild)[ _]hypoxemia", t):
            lo, hi = {"mild": (90, 95), "moderate": (85, 90), "severe": (0, 85)}[m.group(1)]
            add("spo2", S.interval_mask(lo, hi), m.group(0))
        elif m := re.search(r"normal (?:spo2|oxygen saturation)", t):
            add("spo2", S.interval_mask(95, np.inf, True, True), m.group(0))

    # --- categorical attributes -------------------------------------------
    for allowed, src in _rhythm_props(t):
        add("rhythm", CAT_ATTRS["rhythm"].mask(allowed), src)
        break

    Q = CAT_ATTRS["quality"]
    if m := re.search(r"(excellent|good|acceptable|high)\s+(?:signal )?quality", t):
        add("quality", Q.mask(["good"]), m.group(0))
    elif m := re.search(r"(noisy|distorted|poor|unacceptable|low|unfit)\s*(?:signal )?(?:quality)?|motion artifact|symmetric[_ ]unusual|unusual pattern", t):
        if "quality" in t or "noisy" in t or "distorted" in t or "artifact" in t:
            add("quality", Q.mask(["noisy"]), m.group(0))

    D = CAT_ATTRS["sdb"]
    if m := _AHI_NUM.search(t):
        a = float(m.group(1))
        cls = "normal" if a < 5 else "mild" if a < 15 else "moderate" if a < 30 else "severe"
        add("sdb", D.mask([cls]), m.group(0))
    elif m := re.search(r"\b(normal|mild|moderate|severe)\b[^.]{0,30}(?:ahi|sleep apnea|apnea)", t):
        add("sdb", D.mask([m.group(1)]), m.group(0))

    St = CAT_ATTRS["stress"]
    if m := re.search(r"(?:emotional|affective|psychological) state[^.]{0,40}?\b(baseline|stress|amusement|meditation)", t):
        add("stress", St.mask([m.group(1)]), m.group(0))
    for pat, cls in [(r"\bstress(?:ed|ful)?\b(?! label)", "stress"), (r"amusement|amused", "amusement"),
                     (r"meditat\w+", "meditation"), (r"baseline|neutral", "baseline")]:
        if (m := re.search(pat, t)) and ("emotional" in t or "affect" in t or "state" in t or "condition" in t):
            add("stress", St.mask([cls]), m.group(0))
            break

    Sx = CAT_ATTRS["sex"]
    if m := re.search(r"\b(female|woman|f patient)\b", t):
        add("sex", Sx.mask(["female"]), m.group(0))
    elif m := re.search(r"\b(male|man|m patient)\b", t):
        add("sex", Sx.mask(["male"]), m.group(0))
    return props


def props_to_arrays(props: List[Proposition]) -> Dict[str, np.ndarray]:
    """Pack propositions into {attr: bool mask}; missing attrs are absent."""
    return {p.attr: p.mask for p in props}


# --------------------------------------------------------------------------
# 3. Class definitions -> probability queries (zero-shot QA)
# --------------------------------------------------------------------------
# Every option of every PulseLM question category is compiled into
#   (attribute, mask)   using textbook clinical definitions.
# Sources: AHA 2017 BP staging; standard adult HR (60/100 bpm), respiratory
# rate (12/20 br/min) and SpO2 (95 %) cut-offs; AASM AHI severity; short-term
# HRV norms (Shaffer & Ginsberg 2017; Nunan et al. 2010) for SDNN/RMSSD/pNN50.
# HRV cut-offs are the *only* ambiguous definitions; they can optionally be
# re-estimated in the few-shot setting (see evaluate.py --calibrate_k).
HRV_CUTS = {"sdnn": (20.0, 100.0), "rmssd": (20.0, 80.0), "pnn50": (3.0, 40.0)}


def bp_stage_masks() -> Dict[str, np.ndarray]:
    s, d = BP.grid()
    crisis = (s > 180) | (d > 120)
    st2 = ((s >= 140) | (d >= 90)) & ~crisis
    st1 = ((s >= 130) | (d >= 80)) & ~st2 & ~crisis
    elev = (s >= 120) & (s < 130) & (d < 80)
    normal = (s < 120) & (d < 80)
    return {"normal": normal, "elevated": elev, "hypertension_stage1": st1,
            "hypertension_stage2": st2, "hypertensive_crisis": crisis}


def compile_category(category: str, hrv_cuts: Optional[Dict[str, Tuple[float, float]]] = None
                     ) -> Optional[Tuple[str, Dict[str, np.ndarray], Dict[str, str]]]:
    """Return (attribute, {option: mask}, {option: human-readable definition})."""
    cuts = dict(HRV_CUTS, **(hrv_cuts or {}))
    H = NUM_ATTRS["hr"]
    if category == "heart_rate_category":
        return "hr", {"bradycardia": H.interval_mask(-np.inf, 60), "normal": H.interval_mask(60, 100, True, True),
                      "tachycardia": H.interval_mask(100, np.inf, False)}, \
            {"bradycardia": "HR < 60 bpm", "normal": "60 <= HR <= 100 bpm", "tachycardia": "HR > 100 bpm"}
    if category == "blood_pressure_category":
        return "bp", bp_stage_masks(), {
            "normal": "SBP<120 and DBP<80", "elevated": "SBP 120-129 and DBP<80",
            "hypertension_stage1": "SBP 130-139 or DBP 80-89", "hypertension_stage2": "SBP>=140 or DBP>=90",
            "hypertensive_crisis": "SBP>180 or DBP>120"}
    if category in ("hrv_sdnn_category", "hrv_rmssd_category", "hrv_pnn50_category"):
        a = category.split("_")[1]
        lo, hi = cuts[a]
        A = NUM_ATTRS[a]
        return a, {"low": A.interval_mask(-np.inf, lo), "normal": A.interval_mask(lo, hi, True, True),
                   "high": A.interval_mask(hi, np.inf, False)}, \
            {"low": f"{a.upper()} < {lo:g}", "normal": f"{lo:g} <= {a.upper()} <= {hi:g}", "high": f"{a.upper()} > {hi:g}"}
    if category == "rr_category":
        A = NUM_ATTRS["resp"]
        return "resp", {"bradypnea": A.interval_mask(-np.inf, 12), "normal": A.interval_mask(12, 20, True, True),
                        "tachypnea": A.interval_mask(20, np.inf, False)}, \
            {"bradypnea": "RR < 12 /min", "normal": "12 <= RR <= 20 /min", "tachypnea": "RR > 20 /min"}
    if category == "spo2_category":
        A = NUM_ATTRS["spo2"]
        return "spo2", {"normal": A.interval_mask(95, np.inf), "abnormal": A.interval_mask(-np.inf, 95)}, \
            {"normal": "SpO2 >= 95%", "abnormal": "SpO2 < 95% (hypoxemia)"}
    if category == "af_label":
        R = CAT_ATTRS["rhythm"]
        return "rhythm", {"af": R.mask(["af"]), "non_af": ~R.mask(["af"])}, \
            {"af": "rhythm = atrial fibrillation", "non_af": "rhythm != atrial fibrillation"}
    if category == "arrhythmia_category":
        R = CAT_ATTRS["rhythm"]
        return "rhythm", {c: R.mask([c]) for c in R.classes}, {c: f"rhythm = {c}" for c in R.classes}
    if category == "sqi_category":
        Q = CAT_ATTRS["quality"]
        return "quality", {"good_quality": Q.mask(["good"]), "noisy": Q.mask(["noisy"])}, \
            {"good_quality": "quality = good", "noisy": "quality = noisy"}
    if category == "sdb_label":
        D = CAT_ATTRS["sdb"]
        names = {"normal_ahi<5": "normal", "mild_5<=ahi<15": "mild", "moderate_15<=ahi<30": "moderate",
                 "severe_ahi>=30": "severe"}
        return "sdb", {k: D.mask([v]) for k, v in names.items()}, {k: k for k in names}
    if category == "stress_label":
        S = CAT_ATTRS["stress"]
        return "stress", {c: S.mask([c]) for c in S.classes}, {c: f"state = {c}" for c in S.classes}
    return None


# --------------------------------------------------------------------------
# 4. Open-vocabulary compositional queries ("Is HR > 90 and SDNN < 30?")
# --------------------------------------------------------------------------
_Q_ATOM = re.compile(r"(hr|sdnn|rmssd|pnn50|resp|spo2|sbp|dbp|age|bmi)\s*(<=|>=|<|>)\s*" + NUM, re.I)


def compile_query(q: str) -> List[Tuple[str, np.ndarray]]:
    """Compile a conjunction of atomic comparisons into per-attribute masks.
    Independent attributes are combined by product of probabilities; sbp/dbp
    share the joint BP head."""
    atoms: Dict[str, np.ndarray] = {}
    bp_a = bp_b = None
    for attr, op, v in _Q_ATOM.findall(q):
        attr, v = attr.lower(), float(v)
        A = SBP if attr == "sbp" else DBP if attr == "dbp" else NUM_ATTRS[attr]
        lo, hi = (v, np.inf) if op.startswith(">") else (-np.inf, v)
        m = A.interval_mask(lo, hi, lo_closed=(op == ">=") or op.startswith("<"),
                            hi_closed=(op == "<="))
        if attr == "sbp":
            bp_a = m if bp_a is None else bp_a & m
        elif attr == "dbp":
            bp_b = m if bp_b is None else bp_b & m
        else:
            atoms[attr] = m if attr not in atoms else atoms[attr] & m
    out = list(atoms.items())
    if bp_a is not None or bp_b is not None:
        out.append(("bp", BP.mask(bp_a, bp_b)))
    return out
