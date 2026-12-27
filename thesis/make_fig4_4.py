import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(r"E:\Projects\Course Project")


def parse(path):
    rows = {}
    for line in open(path, encoding="utf8"):
        if line.startswith("|") and not line.startswith("|---") and "cheap" not in line.split("|")[1]:
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) < 6:
                continue
            m = re.search(r"([\d\.]+)%", c[2] if "%" in c[2] else "")
            rows[(c[0], c[1])] = c
    return rows


def ratio_and_sav5(path, direct):
    out = {}
    for line in open(path, encoding="utf8"):
        if not line.startswith("|") or line.startswith("|---") or line.split("|")[1].strip() == "cheap":
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if direct:                                   # X27: cheap | expensive | queries | datasets | ca | ea | ratio | 1pt | 2pt | 5pt
            ratio = float(c[6].rstrip("%")) / 100
            sav = float(c[9].split("/")[1].strip().rstrip("%").replace("+", "")) / 100
        else:                                        # X29: cheap | expensive | ratio | 1pt | 2pt | 5pt
            ratio = float(c[2].rstrip("%")) / 100
            sav = float(c[5].split("/")[1].strip().rstrip("%").replace("+", "")) / 100
        out[(c[0], c[1])] = (ratio, sav)
    return out


d = ratio_and_sav5("runs_lrb/x27_20261101_144926.md", True)
c = ratio_and_sav5("runs_lrb/x29_20261101_162859.md", False)
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
fig, ax = plt.subplots(figsize=(7.2, 4.0))
xs = [d[k][0] * 100 for k in d]
ax.scatter(xs, [d[k][1] * 100 for k in d], s=36, color=BLUE, label="direct router, dataset-only (X27)", zorder=3)
ax.scatter([c[k][0] * 100 for k in c], [c[k][1] * 100 for k in c], s=36, color=ORANGE, marker="D", label="cascade, free signals (X29)", zorder=3)
ax.set_xscale("log")
ax.axvline(100, color=MUTED, lw=0.8, ls=":")
ax.text(105, 70, "cheap costs\nmore than\nthe expensive", fontsize=8, color=MUTED, va="center")
ax.set_xlabel("cost of the cheap model as a share of the expensive model's cost (%, log scale)")
ax.set_ylabel("saving at the 5-point tolerance (%)")
ax.set_ylim(-3, 82)
ax.legend(frameon=False, loc="upper right", fontsize=9, bbox_to_anchor=(0.78, 1.0))
ax.set_title("20 cheap / expensive pairs of LLMRouterBench (same 5 datasets, 2,435 queries)", fontsize=9, color=MUTED, loc="left")
os.makedirs("thesis/figures", exist_ok=True)
fig.savefig("thesis/figures/fig4_4_pairs.png", dpi=160, bbox_inches="tight")
print(len(d), len(c))
