"""Figure 1: where speaker information enters the retrieval pipeline. Run: python eval/paper/make_fig1.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

# Determine output directories relative to script location
SCRIPT_DIR = Path(__file__).resolve().parent
FIGURES_DIR = SCRIPT_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7.5,
})
# Okabe-Ito colorblind-safe palette
GREEN, ORANGE, VERM, PURPLE, BLUE, GRAY, DARK = "#009E73", "#E69F00", "#D55E00", "#CC79A7", "#0072B2", "#7F7F7F", "#222222"

fig, ax = plt.subplots(figsize=(6.3, 2.9))
ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")

def box(x0, y0, x1, y1, text, fc="#F4F4F4", ec=DARK, ls="-", lw=0.8, fs=7.5, color=DARK, weight="normal"):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.0",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=fs, color=color,
            fontweight=weight, linespacing=1.15)

def arrow(p0, p1, color=DARK, ls="-", lw=0.9, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, color=color, lw=lw,
                                 ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

def line(xs, ys, color=DARK, ls="-", lw=0.9):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="butt")

def tag(x, y, letter, color):
    ax.add_patch(Circle((x, y), 1.55, fc=color, ec="white", lw=0.6, zorder=5))
    ax.text(x, y, letter, ha="center", va="center", fontsize=7, color="white", fontweight="bold", zorder=6)

# ---- main pipeline ----
box(2, 35, 19, 44, "Indexed turns\n(5,882)")
box(2, 23, 19, 31, "Question")
ax.add_patch(FancyBboxPatch((25, 22), 18, 23, boxstyle="round,pad=0,rounding_size=1.0", fc="white", ec=DARK, lw=0.8))
ax.text(34, 43.2, "Retrieval (100 / branch)", ha="center", va="center", fontsize=6.2, style="italic")
box(27, 33.5, 41, 40.5, "Dense\n(BGE)", fc="#EAF2F8")
box(27, 24, 41, 31, "BM25", fc="#EAF2F8")
box(49, 26, 62, 40, "Score\nfusion\n(0.5 / 0.5)", fc="#F4F4F4")
box(68, 26, 80, 40, "Top-10\ncontext", fc="#F4F4F4")
box(86, 26, 98, 40, "Fixed LLM\n(QA only)", fc="#F4F4F4")

arrow((19, 39.5), (25, 39.5)); arrow((19, 27), (25, 27))
arrow((43, 33), (49, 33)); arrow((62, 33), (68, 33)); arrow((80, 33), (86, 33))

# ---- speaker router ----
box(25, 8, 43, 17, "Speaker router\nnames in question\n$\\rightarrow$ $\\hat{s}$", fc="#FDF1E3", ec=DARK, fs=6.8)
line([10.5, 10.5], [23, 12.5]); arrow((10.5, 12.5), (25, 12.5))

# E: gold override (dashed, upper bounds)
box(2, 0.8, 19, 7.2, "Gold evidence\nspeakers $s^{*}$", fc="white", ec=GRAY, ls="--", color=GRAY, fs=6.8)
line([19, 30], [4, 4], color=GRAY, ls="--")
arrow((30, 4), (30, 8), color=GRAY, ls="--")
tag(23.5, 4, "E", GRAY)
ax.text(32, 4, "replaces $\\hat{s}$ with $s^{*}$ (upper bounds only)", ha="left", va="center", fontsize=6.4, color=GRAY)

# C: hard filter on candidate pool
arrow((34, 17), (34, 22), color=VERM, lw=1.1)
tag(31.2, 19.5, "C", VERM)
ax.text(35.8, 19.5, "restrict to $\\hat{s}$", ha="left", va="center", fontsize=6.6, color=VERM)

# B: soft score term (bus line then stub)
line([43, 55.5], [12.5, 12.5], color=ORANGE, lw=1.1)
arrow((55.5, 12.5), (55.5, 26), color=ORANGE, lw=1.1)
tag(55.5, 17.5, "B", ORANGE)
ax.text(57.3, 17.5, "add $w\\cdot\\mathbb{1}[\\hat{s}]$\nto score", ha="left", va="center", fontsize=6.6, color=ORANGE, linespacing=1.1)

# D: mixed ranking (continue bus)
line([55.5, 74], [12.5, 12.5], color=PURPLE, lw=1.1)
arrow((74, 12.5), (74, 26), color=PURPLE, lw=1.1)
tag(74, 17.5, "D", PURPLE)
ax.text(75.8, 17.5, "$\\alpha$ of top-10 from\n$\\hat{s}$-filtered ranking", ha="left", va="center", fontsize=6.6, color=PURPLE, linespacing=1.1)

# A: prefix in indexed text
tag(2.6, 44, "A", GREEN)
ax.text(10.5, 33.0, "indexed as “Name: text”", ha="center", va="center", fontsize=6.2, color=GREEN)

# budget note
box(63, 0.8, 99, 8.4, "Same budget in every condition:\n100 + 100 candidates, top-10 context,\nevaluation depth 100",
    fc="white", ec="#BBBBBB", lw=0.7, fs=6.4, color=DARK)

# Save to figures/ subfolder and mirror in eval/paper/
fig.savefig(FIGURES_DIR / "fig1_conditions.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(SCRIPT_DIR / "fig1_conditions.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(SCRIPT_DIR / "fig1_preview.png", dpi=170, bbox_inches="tight", pad_inches=0.02)
print("Saved fig1_conditions.pdf and fig1_preview.png")
