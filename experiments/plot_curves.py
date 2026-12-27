"""Plot the Q5 accuracy-cost curves from the CSV written by lrb_curves.py (light, local)."""
import csv
import sys
import collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, dst = sys.argv[1], sys.argv[2]
curves = collections.defaultdict(list)
for r in csv.DictReader(open(src, encoding="utf8")):
    curves[r["curve"]].append((float(r["cost_relative_to_always_expensive"]), float(r["accuracy"])))
fig, ax = plt.subplots(figsize=(8, 5.2), dpi=130)
style = {"dataset prior": ("#999999", "-"), "length": ("#d98c1f", "-"), "token probabilities": ("#1f77b4", "-"),
         "dataset + length + probabilities (V5)": ("#0b3d91", "-"), "random escalation": ("#bbbbbb", "--"),
         "perfect-knowledge bound": ("#2ca02c", ":")}
for name, pts in curves.items():
    if name in style:
        pts = sorted(pts)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], style[name][1], color=style[name][0], lw=2, label=name)
for name, marker in (("always cheap", "o"), ("always expensive", "s"), ("rule: escalate if the 16k cap was hit", "^")):
    for x, y in curves[name]:
        ax.scatter([x], [y], marker=marker, s=60, color="black", zorder=5)
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(6, -12), fontsize=8)
ax.set_xlabel("cost relative to always calling gpt-5 (cheap model always paid first)")
ax.set_ylabel("accuracy")
ax.set_title("Qwen3-8B -> gpt-5 cascade, held-out probabilities (seed 0, 2,435 queries)")
ax.grid(alpha=0.25)
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(dst)
print("saved", dst)
