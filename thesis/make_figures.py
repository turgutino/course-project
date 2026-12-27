"""Figures for the thesis drafts (local, light). Values are typed from result files; the source of every series is in SOURCES below.
Usage: python -I thesis/make_figures.py   (creates or replaces thesis/figures/*.png; these are local derived files)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
SOURCES = {
    "fig4_1_savings": "cascade A, C: runs_lrb/evalranked_20261030_193419.md; dataset-only: x8_dataset_20261024_180848.md; random: Q8 analytic (CARDS.md)",
    "fig4_2_price": "runs_lrb/x5_20261024_183657.md, tolerance 5 points",
    "fig4_3_guarantee": "runs_lrb/x17_20261024_212654.md (plain), x20_20261030_210425.md (8-bet fixed-sequence, union bound), x22b_20261030_215554.md (plug-in)",
}
BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#8d8c86", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})


def save(fig, name):
    path = os.path.join(OUT, name + ".png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def grouped(ax, labels, series, colors, names, fmt="{:.1f}"):
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(labels))
    for i, (vals, c, nm) in enumerate(zip(series, colors, names)):
        bars = ax.bar(x + (i - (n - 1) / 2) * w, vals, w * 0.9, color=c, label=nm)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, fmt.format(v), ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)


# Figure 4.1: realised savings by router
fig, ax = plt.subplots(figsize=(7.2, 3.8))
grouped(ax, ["1 point", "2 points", "5 points"],
        [[2.2, 7.9, 24.8], [11.7, 20.2, 34.0], [9.3, 21.8, 47.9], [16.8, 25.6, 47.8]],
        [GRAY, BLUE, AQUA, ORANGE], ["random escalation", "cascade, P(wrong)", "dataset-only router", "cascade, cost-aware (C)"])
ax.set_ylabel("realised cost saving (%)")
ax.set_xlabel("allowed accuracy loss against always-gpt-5")
ax.set_ylim(0, 58)
ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=8)
ax.set_title("Qwen3-8B -> gpt-5, 2,435 queries, thresholds chosen on training data", fontsize=9, color=MUTED, loc="left")
save(fig, "fig4_1_savings")

# Figure 4.2: price sensitivity at 5 points
fig, ax = plt.subplots(figsize=(7.2, 3.6))
scale = [0.1, 1, 3, 10, 30]
casc = [50.9, 47.8, 41.0, 17.2, 0.0]
direct = [49.2, 48.0, 45.1, 35.2, 6.7]
ax.plot(scale, casc, color=ORANGE, lw=2, marker="o", ms=6, label="cascade, cost-aware")
ax.plot(scale, direct, color=BLUE, lw=2, marker="o", ms=6, label="direct, dataset-only")
for s, a, d in zip(scale, casc, direct):
    up = a > d
    ax.text(s, a + (2.0 if up else -4.5), f"{a:.0f}", ha="center", fontsize=8, color=ORANGE)
    ax.text(s, d + (-4.5 if up else 2.0), f"{d:.0f}", ha="center", fontsize=8, color=BLUE)
ax.set_xscale("log")
ax.set_xticks(scale)
ax.set_xticklabels(["0.1x", "1x\n(real)", "3x", "10x", "30x"])
ax.set_xlabel("cheap model's cost, scaled (1x = 3.4% of the cost of gpt-5)")
ax.set_ylabel("saving at 5 points (%)")
ax.set_ylim(-6, 60)
ax.legend(frameon=False, loc="lower left", fontsize=9)
save(fig, "fig4_2_price")

# Figure 4.3: guarantee
fig, ax = plt.subplots(figsize=(7.2, 3.9))
grouped(ax, ["1 point" + chr(10) + "(plain violates in 50% of draws)", "2 points" + chr(10) + "(plain: 0%)", "5 points" + chr(10) + "(plain: 100%)"],
        [[17.0, 25.6, 49.0], [6.3, 14.8, 34.8], [4.4, 12.0, 30.5], [7.7, 16.3, 36.4]], [GRAY, BLUE, ORANGE, AQUA],
        ["plain threshold (no guarantee)", "8-bet bound, fixed-sequence", "8-bet bound, union bound", "plug-in bound, permuted, fixed-sequence"])
ax.set_ylabel("realised cost saving (%)")
ax.set_xlabel("target accuracy loss (delta = 0.1; guaranteed rules never violated in these draws)")
ax.set_ylim(0, 64)
ax.legend(frameon=False, loc="upper left", fontsize=8)
save(fig, "fig4_3_guarantee")
with open(os.path.join(OUT, "SOURCES.txt"), "w", encoding="utf8") as f:
    f.write("\n".join(f"{k}: {v}" for k, v in SOURCES.items()) + "\n")
print("ok")
