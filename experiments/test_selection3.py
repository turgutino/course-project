"""X21c: coverage of the whole threshold-selection procedure on a synthetic population. See CARDS.md card X21.

Usage (course-project folder, no python -I): python experiments/test_selection.py --out runs/lrb/x21_<TS>.md
"""
import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from routerkit.guarantee import choose_guaranteed
from routerkit.guarantee_fs import choose_valid
from routerkit.guarantee_fs3 import choose_valid_shuffled
from routerkit.bounds_plugin import betting_ucb_plugin

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--trials", type=int, default=300)
a = ap.parse_args()
if os.path.exists(a.out):
    sys.exit("exists")
t0 = time.time()
DELTA = 0.1
rng = np.random.default_rng(7)
N = 20000
wrong = rng.random(N) < 0.35                       # X21b: harder population (expensive mostly right when cheap is right)
score = np.clip(0.30 * wrong + rng.normal(0.35, 0.2, N), 0, 1)           # weaker score
s_c = (~wrong).astype(float)
s_e = (rng.random(N) < np.where(wrong, 0.75, 0.97)).astype(float)
c_c, c_e = np.full(N, 0.03), rng.uniform(0.5, 1.5, N)


def true_loss(tau):
    if tau is None:
        return 0.0
    e = score > tau
    return float((s_e - np.where(e, s_e, s_c)).mean())


def _sorted_by_score(i):
    return i[np.argsort(score[i])]                               # storage order correlated with the score (label-independent)


RULES = {"fixed-sequence, 8 bets": lambda i, t: choose_valid(score[i], s_c[i], s_e[i], c_c[i], c_e[i], tol=t, delta=DELTA, rule="fixed-sequence"),
         "fixed-sequence, plug-in, permuted": lambda i, t: choose_valid_shuffled(betting_ucb_plugin, score[i], s_c[i], s_e[i], c_c[i], c_e[i], tol=t, delta=DELTA),
         "fixed-sequence, plug-in, permuted, sample stored sorted by score": lambda i, t: choose_valid_shuffled(betting_ucb_plugin, score[_sorted_by_score(i)], s_c[_sorted_by_score(i)], s_e[_sorted_by_score(i)], c_c[_sorted_by_score(i)], c_e[_sorted_by_score(i)], tol=t, delta=DELTA)}
L = [f"# X21c: coverage of the whole selection procedure (synthetic population N = {N}, delta {DELTA}, {a.trials} calibration samples per cell); run {time.strftime('%Y-%m-%d %H:%M')}", "",
     "| target (pts) | n | rule | violation rate (true loss of selected threshold > target) | mean true loss (pts) | mean true saving vs always-expensive | cheap region found |", "|---|---|---|---|---|---|---|"]
for tol in (0.01, 0.03, 0.05):
    for n in (400, 1600):
        samples = [rng.choice(N, size=n, replace=False) for _ in range(a.trials)]
        for r, fn in RULES.items():
            viol, loss, sav, found = 0, [], [], 0
            for i in samples:
                th = fn(i, tol)
                tl = true_loss(th.tau)
                viol += tl > tol
                loss.append(tl * 100)
                if th.tau is None:
                    sav.append(0.0)
                else:
                    e = score > th.tau
                    sav.append(1 - (c_c + np.where(e, c_e, 0)).sum() / c_e.sum())
                    found += 1
            L.append(f"| {tol * 100:.0f} | {n} | {r} | {viol / a.trials:.1%} | {np.mean(loss):+.2f} | {np.mean(sav):+.1%} | {found / a.trials:.0%} |")
        print("tol", tol, "n", n, "done", flush=True)
L.append(f"\nelapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
