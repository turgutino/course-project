"""X22 step 1: coverage and slack of the plug-in betting bound versus the 8-bet bound and empirical Bernstein. See CARDS.md card X22.
Usage (course-project folder, no python -I): python experiments/test_bounds2.py --out runs/lrb/x22a_<TS>.md
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from routerkit.bounds import betting_ucb, eb_ucb
from routerkit.bounds_plugin import betting_ucb_plugin

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
if os.path.exists(a.out):
    sys.exit("exists")
t0 = time.time()
rng = np.random.default_rng(0)
cases = {"mostly zero (escalate almost always)": (0.02, 0.93, 0.05), "typical (some loss, some gain)": (0.10, 0.80, 0.10),
         "loss heavy": (0.05, 0.40, 0.55), "gain heavy": (0.45, 0.45, 0.10), "rare losses, boundary": (0.0, 0.96, 0.04)}   # P(-1), P(0), P(+1)
BOUNDS = {"empirical Bernstein": eb_ucb, "betting, 8 bets": betting_ucb, "betting, plug-in (X22)": betting_ucb_plugin}
L = [f"# X22 step 1: coverage of upper bounds (delta 0.1, nominal coverage 90%); run {time.strftime('%Y-%m-%d %H:%M')}", "",
     "| distribution | true mean | n | bound | coverage | mean slack |", "|---|---|---|---|---|---|"]
bad = 0
for name, p in cases.items():
    mu = -p[0] + p[2]
    for n in (100, 400, 1600):
        trials = 800 if n <= 400 else 300
        data = [rng.choice([-1, 0, 1], size=n, p=p).astype(float) for _ in range(trials)]
        for bn, fn in BOUNDS.items():
            ub = np.array([fn(x) for x in data])
            cov = (ub >= mu).mean()
            L.append(f"| {name} | {mu:+.2f} | {n} | {bn} | {cov:.1%} | {(ub - mu).mean():+.3f} |")
            if cov < 0.90 - 3 * np.sqrt(0.09 / trials):
                bad += 1
L.append(f"\nINVALID cases (coverage below 90% minus 3 Monte-Carlo sd): {bad}")
L.append(f"elapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
