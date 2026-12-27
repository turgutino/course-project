"""X20: formally valid selection rules (fixed-sequence, union bound) versus the X17 rule (cheapest admitted, no correction). See CARDS.md card X20.

Usage (course-project folder, no python -I): python experiments/lrb_x20.py --config configs/lrb_gpt5.toml --seeds 0,1 --out runs/lrb/x20_<TS>.md
"""
import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.model_selection import KFold

from routerkit.config import Config
from routerkit.data import load_lrb_pair
from routerkit.guarantee import choose_guaranteed
from routerkit.guarantee_fs import choose_valid
from routerkit.ranking import rank_scores

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", default="0,1")
ap.add_argument("--delta", type=float, default=0.1)
a = ap.parse_args()
if os.path.exists(a.out):
    sys.exit("exists")
t0 = time.time()
cfg = Config.load(a.config)
seeds = [int(s) for s in a.seeds.split(",")]
d = load_lrb_pair(cfg.compact, cfg.features, cfg.cheap, cfg.expensive)
n = len(d)
RULES = {"X17 rule (no correction)": lambda s, tr, t: choose_guaranteed(s, d.s_cheap[tr], d.s_exp[tr], d.c_cheap[tr], d.c_exp[tr], tol=t, delta=a.delta, rule="betting"),
         "fixed-sequence": lambda s, tr, t: choose_valid(s, d.s_cheap[tr], d.s_exp[tr], d.c_cheap[tr], d.c_exp[tr], tol=t, delta=a.delta, rule="fixed-sequence"),
         "union bound": lambda s, tr, t: choose_valid(s, d.s_cheap[tr], d.s_exp[tr], d.c_cheap[tr], d.c_exp[tr], tol=t, delta=a.delta, rule="union")}
res = {(t, r): [] for t in cfg.tolerances for r in RULES}
for seed in seeds:
    fold = np.zeros(n, int)
    for task in np.unique(d.tasks):
        ii = np.where(d.tasks == task)[0]
        for f, (_, te) in enumerate(KFold(cfg.outer_folds, shuffle=True, random_state=seed).split(ii)):
            fold[ii[te]] = f
    store = []
    for f in range(cfg.outer_folds):
        te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
        s_te = rank_scores(d, tr, te)["C"]
        s_tr = np.zeros(len(tr))
        for itr, ite in KFold(cfg.inner_folds, shuffle=True, random_state=seed + 100).split(tr):
            s_tr[ite] = rank_scores(d, tr[itr], tr[ite])["C"]
        store.append((te, tr, s_te, s_tr))
    for t in cfg.tolerances:
        for r, fn in RULES.items():
            esc = np.zeros(n, int)
            for te, tr, s_te, s_tr in store:
                th = fn(s_tr, tr, t)
                esc[te] = 2 if th.tau is None else (s_te > th.tau).astype(int)
            acc = np.where(esc >= 1, d.s_exp, d.s_cheap).mean()
            cost = np.where(esc == 2, d.c_exp, d.c_cheap + np.where(esc == 1, d.c_exp, 0)).sum()
            res[(t, r)].append(((d.s_exp.mean() - acc) * 100, 1 - cost / d.c_exp.sum()))
    print("seed", seed, "done", flush=True)
L = [f"# X20: selection rules for the guaranteed threshold ({cfg.cheap} -> {cfg.expensive}, ranking C, delta {a.delta}, seeds {seeds}); run {time.strftime('%Y-%m-%d %H:%M')}", "",
     "| target (pts) | rule | realised loss (pts) | saving | violation rate |", "|---|---|---|---|---|"]
for t in cfg.tolerances:
    for r in RULES:
        v = np.array(res[(t, r)])
        L.append(f"| {t * 100:.0f} | {r} | {v[:, 0].mean():+.2f} | {v[:, 1].mean():+.1%} | {(v[:, 0] > t * 100).mean():.0%} |")
L.append(f"\nelapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
