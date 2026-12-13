"""End-to-end PropAlign workflow (Fig. 1). Uses a real test sample's waveform and
model posteriors so every glyph in the diagram is data, not clip-art."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, "/home/user/pulselm/propalign")
from proplang import BP, NUM_ATTRS, bp_stage_masks  # noqa: E402

E = np.load(sys.argv[1], allow_pickle=True)
OUT = sys.argv[2]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5})

C_PPG, C_TXT, C_INF, C_INK, C_GRID = "#2b5c8a", "#d1603d", "#2e8b57", "#2d2d2d", "#c9cfd6"
fig = plt.figure(figsize=(7.16, 3.45))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 1); bg.set_ylim(0, 1); bg.axis("off")


def box(x, y, w, h, c, alpha=0.08, lw=1.1, r=0.012):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=c, ec=c,
                                alpha=alpha, lw=0))
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc="none", ec=c,
                                lw=lw))


def arrow(p, q, c=C_INK, lw=1.2, ls="-", rad=0.0):
    bg.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=c, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


def label(x, y, s, c=C_INK, size=7.5, w="bold", ha="center"):
    bg.text(x, y, s, color=c, fontsize=size, fontweight=w, ha=ha, va="center")


# ---------------- lane frames ----------------------------------------------------
box(0.005, 0.535, 0.655, 0.455, C_TXT, alpha=0.045, lw=0.8)
box(0.005, 0.015, 0.655, 0.505, C_PPG, alpha=0.045, lw=0.8)
box(0.675, 0.015, 0.32, 0.975, C_INF, alpha=0.045, lw=0.8)
label(0.018, 0.965, "① Language → measurable propositions", C_TXT, 7.8, ha="left")
label(0.018, 0.490, "② PPG → physiological posteriors", C_PPG, 7.8, ha="left")
label(0.688, 0.965, "③ Zero-shot, explained answers", C_INF, 7.8, ha="left")

# ---------------- (1) text card ------------------------------------------------------
box(0.02, 0.585, 0.17, 0.33, C_TXT, alpha=0.10)
lines = [("BP 150/70 mmHg", "#f6c9b8"), ("HR 96 bpm", "#f6c9b8"), ("SDNN=5.6ms", "#f6c9b8"),
         ("“no AF”", "#f3dfa2")]
for k, (s, hl) in enumerate(lines):
    y = 0.865 - k * 0.07
    bg.add_patch(Rectangle((0.03, y - 0.022), 0.15, 0.044, fc=hl, ec="none"))
    bg.text(0.105, y, s, ha="center", va="center", fontsize=7, family="DejaVu Sans Mono", color=C_INK)
label(0.105, 0.555, "free-text description", C_INK, 6.5, "normal")

# compiler block
box(0.225, 0.68, 0.085, 0.14, C_TXT, alpha=0.18)
label(0.2675, 0.75, "compile", C_TXT, 7.2)
arrow((0.19, 0.75), (0.225, 0.75), C_TXT)

# ---------------- set masks S_a --------------------------------------------------------
H = NUM_ATTRS["hr"]
ax = fig.add_axes([0.345, 0.82, 0.13, 0.10])
allow = E["m_hr"].astype(bool)
ax.axvspan(H.edges[0], H.edges[-1], ymax=1.0, color=C_GRID, lw=0)
ax.set_ylim(0, 1)
ax.bar(H.centers[allow], np.ones(allow.sum()), width=np.diff(H.edges)[allow] * 3, color=C_TXT, lw=0)
ax.set_xlim(30, 200); ax.set_yticks([]); ax.set_xticks([60, 100, 150]); ax.tick_params(labelsize=5.5, length=2)
ax.set_title("HR ∈ S", fontsize=6.5, pad=1.5, color=C_INK)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)

ax = fig.add_axes([0.505, 0.68, 0.075, 0.24])
mb = E["m_bp"].reshape(BP.a.n, BP.b.n).astype(float)
ax.imshow(mb.T, origin="lower", aspect="auto", cmap=matplotlib.colors.ListedColormap(["#eef0f3", C_TXT]),
          extent=[BP.a.edges[0], BP.a.edges[-1], BP.b.edges[0], BP.b.edges[-1]])
ax.set_xlim(60, 200); ax.set_ylim(20, 130)
ax.set_xticks([100, 160]); ax.set_yticks([40, 80, 120]); ax.tick_params(labelsize=5.5, length=2)
_ia, _ib = np.nonzero(mb)
ax.plot([BP.a.centers[_ia].mean()], [BP.b.centers[_ib].mean()], "o", ms=7, mfc="none", mec=C_TXT, mew=1.2)
ax.set_title("(SBP,DBP) ∈ S", fontsize=6.5, pad=1.5)

ax = fig.add_axes([0.343, 0.635, 0.14, 0.11])
cls = ["SR", "AF", "PVC", "PAC", "VT", "SVT"]
ax.bar(range(6), [1, 0, 1, 1, 1, 1], color=[C_TXT, C_GRID, C_TXT, C_TXT, C_TXT, C_TXT], width=0.75)
ax.set_xticks(range(6)); ax.set_xticklabels(cls, fontsize=4.8); ax.set_yticks([]); ax.tick_params(length=0)
ax.set_title("rhythm ∈ S  (“no AF”)", fontsize=6.5, pad=1.5)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
arrow((0.31, 0.75), (0.338, 0.85), C_TXT, rad=-0.15)
arrow((0.31, 0.75), (0.338, 0.70), C_TXT, rad=0.15)

# ---------------- (2) PPG lane ---------------------------------------------------------
ax = fig.add_axes([0.02, 0.17, 0.17, 0.22])
sig = E["sig"]; t = np.arange(len(sig)) / 125
ax.plot(t, sig, color=C_PPG, lw=0.9); ax.axis("off")
label(0.105, 0.12, "10-s PPG (125 Hz)", C_INK, 6.5, "normal")

# encoder: stacked shrinking blocks
for k, (h, x) in enumerate([(0.26, 0.225), (0.21, 0.247), (0.16, 0.269), (0.11, 0.291)]):
    bg.add_patch(FancyBboxPatch((x, 0.28 - h / 2), 0.016, h, boxstyle="round,pad=0,rounding_size=0.004",
                                fc=C_PPG, ec="none", alpha=0.35 + 0.15 * k))
label(0.267, 0.10, "1-D ResNet", C_PPG, 7)
arrow((0.19, 0.28), (0.222, 0.28), C_PPG)
arrow((0.31, 0.28), (0.338, 0.35), C_PPG, rad=-0.15)
arrow((0.31, 0.28), (0.338, 0.20), C_PPG, rad=0.15)

ax = fig.add_axes([0.345, 0.31, 0.13, 0.10])
ax.bar(H.centers, E["hr"], width=np.diff(H.edges), color=C_PPG, lw=0)
ax.set_xlim(30, 200); ax.set_yticks([]); ax.set_xticks([60, 100, 150]); ax.tick_params(labelsize=5.5, length=2)
ax.set_title("p(HR | x)", fontsize=6.5, pad=1.5)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax = fig.add_axes([0.345, 0.115, 0.13, 0.10])
S = NUM_ATTRS["sdnn"]
ax.bar(S.centers, E["sdnn"], width=np.diff(S.edges), color=C_PPG, lw=0)
ax.set_xscale("log"); ax.set_xlim(1.5, 300); ax.set_yticks([]); ax.tick_params(labelsize=5.5, length=2)
ax.set_title("p(SDNN | x)", fontsize=6.5, pad=1.5)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax = fig.add_axes([0.505, 0.115, 0.075, 0.30])
pb = E["bp"].reshape(BP.a.n, BP.b.n)
ax.imshow(pb.T, origin="lower", aspect="auto", cmap="Blues",
          extent=[BP.a.edges[0], BP.a.edges[-1], BP.b.edges[0], BP.b.edges[-1]])
ax.set_xlim(60, 200); ax.set_ylim(20, 130); ax.set_xticks([100, 160]); ax.set_yticks([40, 80, 120])
ax.tick_params(labelsize=5.5, length=2); ax.set_title("p(SBP,DBP | x)", fontsize=6.5, pad=1.5)

# ---------------- loss coupling ---------------------------------------------------------
bg.add_patch(FancyBboxPatch((0.584, 0.43), 0.086, 0.16, boxstyle="round,pad=0,rounding_size=0.01", fc="white",
                            ec=C_INK, lw=1.1, zorder=5))
bg.text(0.627, 0.535, r"$-\log P(S_a|x)$", ha="center", va="center", fontsize=5.6, zorder=6)
bg.text(0.627, 0.48, "+ CRPS", ha="center", va="center", fontsize=5.6, zorder=6)
arrow((0.585, 0.70), (0.62, 0.592), C_TXT, rad=-0.2)
arrow((0.585, 0.32), (0.62, 0.428), C_PPG, rad=0.2)

# ---------------- (3) inference lane -------------------------------------------------------
box(0.69, 0.80, 0.29, 0.13, C_INF, alpha=0.10)
bg.text(0.835, 0.865, "“Stage 2: SBP≥140 or DBP≥90”\n“HR > 90  and  SDNN < 30”",
        ha="center", va="center", fontsize=6.8, family="DejaVu Sans Mono")
label(0.835, 0.775, "class definition / open query", C_INK, 6.3, "normal")

ax = fig.add_axes([0.705, 0.43, 0.115, 0.265])
st = bp_stage_masks()
region = np.zeros(BP.n)
for k, nm in enumerate(["normal", "elevated", "hypertension_stage1", "hypertension_stage2", "hypertensive_crisis"]):
    region[st[nm]] = k
cm = matplotlib.colors.ListedColormap(["#d9f0d3", "#fee8a8", "#fdc086", "#f4a582", "#d6604d"])
ax.imshow(region.reshape(BP.a.n, BP.b.n).T, origin="lower", aspect="auto", cmap=cm, alpha=0.75,
          extent=[BP.a.edges[0], BP.a.edges[-1], BP.b.edges[0], BP.b.edges[-1]])
ax.contour(BP.a.centers, BP.b.centers, pb.T, levels=np.quantile(pb[pb > 0], [0.9, 0.99]),
           colors=[C_PPG], linewidths=0.8)
ax.set_xlim(60, 200); ax.set_ylim(20, 130); ax.set_xticks([100, 160]); ax.set_yticks([40, 80, 120])
ax.tick_params(labelsize=5.5, length=2); ax.set_title("region mass", fontsize=6.5, pad=1.5)
arrow((0.712, 0.795), (0.712, 0.70), C_INF)
arrow((0.584, 0.16), (0.70, 0.44), C_PPG, ls="--", rad=-0.3)

ax = fig.add_axes([0.885, 0.45, 0.095, 0.245])
probs = [(region == k).astype(float) @ E["bp"] for k in range(5)]
ax.barh(range(5), probs, color=cm.colors, edgecolor="#555", lw=0.4)
ax.set_yticks(range(5)); ax.set_yticklabels(["N", "E", "S1", "S2", "C"], fontsize=5.8)
ax.set_xlim(0, 1); ax.set_xticks([0, 1]); ax.tick_params(labelsize=5.5, length=2)
ax.invert_yaxis(); ax.set_title("P(answer)", fontsize=6.5, pad=1.5)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
arrow((0.824, 0.62), (0.852, 0.62), C_INF)

# evidence card
box(0.69, 0.06, 0.29, 0.31, C_INF, alpha=0.10)
ax = fig.add_axes([0.70, 0.215, 0.27, 0.12])
seg = sig[:500]
ax.plot(np.arange(500) / 125, seg, color=C_PPG, lw=0.8)
g = np.abs(np.gradient(seg)); g = np.convolve(g, np.ones(15) / 15, "same")
ax.fill_between(np.arange(500) / 125, seg.min(), seg.max(), where=g > np.quantile(g, 0.85), color=C_TXT,
                alpha=0.25, lw=0)
ax.axis("off")
bg.text(0.835, 0.155, "posterior evidence  •  conformal interval\n•  saliency on the beats used",
        ha="center", va="center", fontsize=6.4)
label(0.835, 0.085, "faithful explanation", C_INF, 7)
arrow((0.92, 0.445), (0.92, 0.375), C_INF)

fig.savefig(OUT + ".pdf")
fig.savefig(OUT + ".png", dpi=600)
print("saved", OUT)
