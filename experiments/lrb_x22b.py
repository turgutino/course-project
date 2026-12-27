"""X22 step 2: fixed-sequence selection with the 8-bet bound versus the plug-in bound (full calibration and random subsets). See CARDS.md card X22.

Usage (course-project folder, no python -I): python experiments/lrb_x22.py --config configs/lrb_gpt5.toml --seeds 0,1 --out runs/lrb/x22_<TS>.md
"""
import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.model_selection import KFold

from routerkit.bounds import betting_ucb
from routerkit.bounds_plugin import betting_ucb_plugin
from routerkit.config import Config
from routerkit.data import load_lrb_pair
from routerkit.guarantee_fs3 import choose_valid_shuffled as choose_valid_with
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
BOUNDS = {"8-bet bound": betting_ucb, "plug-in bound": betting_ucb_plugin}
SIZES = ["full", 800, 400]
DRAWS = 6
rng = np.random.default_rng(5)
res = {(t, m, b): [] for t in cfg.tolerances for m in SIZES for b in BOUNDS}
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
        for m in SIZES:
            for _ in range(DRAWS if m != "full" else 1):
                subs = [np.arange(len(tr)) if m == "full" else rng.permutation(len(tr))[:m] for (te, tr, s_te, s_tr) in store]
                for b, fn in BOUNDS.items():
                    esc = np.zeros(n, int)
                    for (te, tr, s_te, s_tr), sub in zip(store, subs):
                        i = tr[sub]
                        th = choose_valid_with(fn, s_tr[sub], d.s_cheap[i], d.s_exp[i], d.c_cheap[i], d.c_exp[i], tol=t, delta=a.delta)
                        esc[te] = 2 if th.tau is None else (s_te > th.tau).astype(int)
                    acc = np.where(esc >= 1, d.s_exp, d.s_cheap).mean()
                    cost = np.where(esc == 2, d.c_exp, d.c_cheap + np.where(esc == 1, d.c_exp, 0)).sum()
                    res[(t, m, b)].append(((d.s_exp.mean() - acc) * 100, 1 - cost / d.c_exp.sum()))
    print("seed", seed, "done", flush=True)
L = [f"# X22b: fixed-sequence selection with permuted losses, 8-bet versus plug-in bound ({cfg.cheap} -> {cfg.expensive}, ranking C, delta {a.delta}, seeds {seeds}); run {time.strftime('%Y-%m-%d %H:%M')}", "",
     "Calibration = all training queries of each outer fold (full, about 1,900) or random subsets of 800 / 400 queries (6 draws per seed). Violation = pooled held-out loss above the target.", "",
     "| target (pts) | calibration queries | bound | realised loss (pts) | saving | violation rate |", "|---|---|---|---|---|---|"]
for t in cfg.tolerances:
    for m in SIZES:
        for b in BOUNDS:
            v = np.array(res[(t, m, b)])
            L.append(f"| {t * 100:.0f} | {m} | {b} | {v[:, 0].mean():+.2f} | {v[:, 1].mean():+.1%} | {(v[:, 0] > t * 100).mean():.0%} |")
L.append(f"\nelapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
