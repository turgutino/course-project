"""Summary figure for REPORT_E2.md: honest realised cost saving at 1 / 2 / 5 points of accuracy loss (gpt-5 pair).

Numbers are copied from experiments/CARDS.md (sources: Q1 honest, X12 intervals, Q8, X8, bound; random escalation analytic).
Intervals (95% query bootstrap, seed 0) exist for cascade A, cascade C and the direct dataset-only router (X12).
Usage: python -I experiments/plot_summary.py runs_lrb/summary_savings.png
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

tol = ["1 point", "2 points", "5 points"]
bars = [
    ("random escalation", [2.2, 7.9, 24.8], None, "#bbbbbb"),
    ("dataset prior (P(wrong))", [6.0, 6.0, 10.1], None, "#8c8c8c"),
    ("answer length (P(wrong))", [1.6, 6.5, 22.7], None, "#d98c1f"),
    ("cascade A: own token probabilities", [12.7, 21.6, 33.8], [(11.1, 14.6), (19.2, 24.3), (30.5, 37.2)], "#6aa5d8"),
    ("direct dataset-only, cost-aware", [9.5, 21.1, 48.3], [(6.9, 12.2), (17.6, 24.7), (44.3, 52.1)], "#7bbf7b"),
    ("cascade C: probabilities, cost-aware", [16.9, 25.5, 48.9], [(14.3, 19.7), (22.4, 28.8), (45.0, 52.9)], "#0b3d91"),
    ("perfect-knowledge bound", [80.1, 83.0, 89.1], None, "#2ca02c"),
]
fig, ax = plt.subplots(figsize=(10, 5.6), dpi=130)
w = 0.11
x = np.arange(len(tol))
for i, (name, vals, cis, col) in enumerate(bars):
    pos = x + (i - (len(bars) - 1) / 2) * w
    ax.bar(pos, vals, w * 0.95, label=name, color=col)
    if cis:
        ax.errorbar(pos, vals, yerr=[[v - c[0] for v, c in zip(vals, cis)], [c[1] - v for v, c in zip(vals, cis)]], fmt="none", ecolor="black", capsize=2, lw=1)
ax.set_xticks(x)
ax.set_xticklabels(tol)
ax.set_xlabel("accuracy loss allowed versus always calling gpt-5")
ax.set_ylabel("realised cost saving (%)")
ax.set_title("Qwen3-8B -> gpt-5, 2,435 queries, thresholds chosen on training data only")
ax.grid(axis="y", alpha=0.25)
ax.legend(fontsize=7.5, loc="upper left")
fig.tight_layout()
fig.savefig(sys.argv[1])
print("saved", sys.argv[1])
