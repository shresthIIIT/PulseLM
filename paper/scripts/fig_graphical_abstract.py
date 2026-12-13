"""Graphical abstract (3 in wide) for the JSEN abstract box. Uses a real test window."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, "/home/user/pulselm/propalign")
from proplang import NUM_ATTRS  # noqa: E402

E = np.load(sys.argv[1], allow_pickle=True)
OUT = sys.argv[2]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
C_PPG, C_TXT, C_INF, C_INK = "#2b5c8a", "#d1603d", "#2e8b57", "#2d2d2d"

fig = plt.figure(figsize=(3.0, 1.8))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 1); bg.set_ylim(0, 1); bg.axis("off")


def box(x, y, w, h, c):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.02", fc=c, ec=c,
                                alpha=0.09, lw=0))
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.02", fc="none",
                                ec=c, lw=0.9))


def arrow(p, q, c=C_INK):
    bg.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=c, lw=1.1))


# PPG input
box(0.02, 0.56, 0.40, 0.38, C_PPG)
bg.text(0.22, 0.89, "PPG window", ha="center", fontsize=7, weight="bold", color=C_PPG)
ax = fig.add_axes([0.04, 0.60, 0.36, 0.24]); ax.axis("off")
s = E["sig"].astype(float)[:500]
ax.plot(np.arange(len(s)) / 125, s, color=C_PPG, lw=0.8)

# text input
box(0.02, 0.06, 0.40, 0.42, C_TXT)
bg.text(0.22, 0.43, "Clinical language", ha="center", fontsize=7, weight="bold", color=C_TXT)
for k, t in enumerate(["“tachycardic?”", "“SBP ≥ 130 and", "  HR > 80?”"]):
    bg.text(0.05, 0.33 - k * 0.085, t, fontsize=6.6, family="DejaVu Sans Mono", color=C_INK)

# posterior (centre)
arrow((0.42, 0.75), (0.50, 0.63), C_PPG)
arrow((0.42, 0.27), (0.50, 0.40), C_TXT)
box(0.50, 0.30, 0.22, 0.42, C_INK)
bg.text(0.61, 0.665, "posterior", ha="center", fontsize=6.8, weight="bold")
H = NUM_ATTRS["hr"]
ax = fig.add_axes([0.515, 0.40, 0.19, 0.22])
m = H.centers >= 100
ax.bar(H.centers, E["hr"], width=np.diff(H.edges), color=np.where(m, C_INF, "#9db3c8"), lw=0)
ax.set_xlim(55, 125); ax.set_yticks([]); ax.set_xticks([60, 100])
ax.tick_params(labelsize=5.5, length=2, pad=1)
for sp in ["top", "right", "left"]:
    ax.spines[sp].set_visible(False)
ax.axvspan(100, 125, color=C_INF, alpha=0.18, lw=0)
ax.text(57, ax.get_ylim()[1]*0.9, "HR", fontsize=5.8)

# answer
arrow((0.72, 0.51), (0.77, 0.51))
box(0.77, 0.20, 0.215, 0.62, C_INF)
bg.text(0.877, 0.75, "Answer", ha="center", fontsize=7, weight="bold", color=C_INF)
bg.text(0.877, 0.62, "P = ∫ posterior", ha="center", fontsize=5.4)
bg.text(0.877, 0.54, "over the set", ha="center", fontsize=5.4)
bg.text(0.877, 0.43, "+ interval", ha="center", fontsize=6)
bg.text(0.877, 0.35, "+ saliency", ha="center", fontsize=6)
bg.text(0.877, 0.26, "no labels", ha="center", fontsize=6, style="italic", color=C_INF)
bg.text(0.595, 0.175, "PropAlign", ha="center", fontsize=8.5, weight="bold", color=C_INK)
bg.text(0.595, 0.105, "language as", ha="center", fontsize=5.6, color=C_INK)
bg.text(0.595, 0.045, "measurable sets", ha="center", fontsize=5.6, color=C_INK)
fig.savefig(OUT + ".png", dpi=600)
fig.savefig(OUT + ".pdf")
