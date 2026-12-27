"""Diagnostic for X23: loss curve of the leave-one-task-out ranking-C scores by escalation fraction (read-only, prints a table).
Usage (course-project folder, no python -I): python experiments/diag_x23.py --config configs/lrb_gpt5.toml --out runs/lrb/diagx23_<TS>.md
"""
import argparse
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from routerkit.config import Config
from routerkit.data import load_lrb_pair
from routerkit.ranking import rank_scores

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
if os.path.exists(a.out):
    sys.exit("exists")
cfg = Config.load(a.config)
d = load_lrb_pair(cfg.compact, cfg.features, cfg.cheap, cfg.expensive)
L = ["# X23 diagnostic: loss (points) of the leave-one-task-out ranking C by escalation fraction f (threshold = (1 - f) quantile of the target's own scores)", "",
     "| held-out task | n | f = 0.95 | 0.9 | 0.8 | 0.6 | 0.4 | 0.2 |", "|---|---|---|---|---|---|---|---|"]
for target in [t for t in np.unique(d.tasks) if (d.tasks == t).sum() >= 1000]:
    T = np.where(d.tasks == target)[0]
    N = np.where(d.tasks != target)[0]
    s = rank_scores(d, N, T)["C"]
    row = []
    for f in (0.95, 0.9, 0.8, 0.6, 0.4, 0.2):
        e = s > np.quantile(s, 1 - f)
        row.append((d.s_exp[T] - np.where(e, d.s_exp[T], d.s_cheap[T])).mean() * 100)
    L.append(f"| {target} | {len(T)} | " + " | ".join(f"{x:+.2f}" for x in row) + " |")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
