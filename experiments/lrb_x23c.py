"""X23c: transfer-informed betting for a new task type. See CARDS.md card X23.

Usage (course-project folder, no python -I): python experiments/lrb_x23.py --config configs/lrb_gpt5.toml --out runs/lrb/x23_<TS>.md
"""
import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.model_selection import KFold

from routerkit.bounds_plugin import betting_ucb_plugin
from routerkit.bounds_tib import betting_ucb_tib
from routerkit.config import Config
from routerkit.data import load_lrb_pair
from routerkit.ranking import rank_scores
from routerkit.ranking2 import rank_scores2

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--draws", type=int, default=20)
ap.add_argument("--delta", type=float, default=0.1)
a = ap.parse_args()
if os.path.exists(a.out):
    sys.exit("exists")
t0 = time.time()
cfg = Config.load(a.config)
d = load_lrb_pair(cfg.compact, cfg.features, cfg.cheap, cfg.expensive)
tasks = [t for t in np.unique(d.tasks) if (d.tasks == t).sum() >= 1000]
FR = np.round(np.arange(0.95, -0.001, -0.05), 2)          # escalation fractions, walked from conservative to cheap
KS, TOLS, NEFF = (100, 200, 400, 600), (0.02, 0.05), 50.0
rng = np.random.default_rng(11)


def tau_at(scores, f):
    if f >= 1:
        return -np.inf
    if f <= 0:
        return np.inf
    return float(np.quantile(scores, 1 - f))


L = [f"# X23c: transfer-informed betting for a new task type (delta {a.delta}, n_eff {NEFF:.0f}, {a.draws} draws per cell); run {time.strftime('%Y-%m-%d %H:%M')}", "",
     "Target task held out; ranking-C scores from a model fitted on the other tasks; calibration = k random labelled queries of the target task; loss and saving measured on all other queries of the target task. Violation = loss on those queries above the target.", "",
     "| held-out task | target (pts) | k | bound | mean loss (pts) | mean saving | violation rate | cheap region found |", "|---|---|---|---|---|---|---|---|"]
for target in tasks:
    T = np.where(d.tasks == target)[0]
    N = np.where(d.tasks != target)[0]
    sT = np.zeros(len(d))
    sT[T] = rank_scores2(d, N, T, norm_idx=np.concatenate([N, T]))["C"]        # normalise the new task with its own unlabelled features
    sN = np.zeros(len(d))
    for itr, ite in KFold(4, shuffle=True, random_state=0).split(N):
        sN[N[ite]] = rank_scores(d, N[itr], N[ite])["C"]
    prior = {}
    for f in FR:
        tau = tau_at(sN[N], f)
        e = sN[N] > tau
        y = (1.0 - (d.s_exp[N] - np.where(e, d.s_exp[N], d.s_cheap[N]))) / 2.0
        prior[f] = (float(y.mean()), float(y.var()))
    dloss = lambda idx, tau, sc: d.s_exp[idx] - np.where(sc > tau, d.s_exp[idx], d.s_cheap[idx])
    for tol in TOLS:
        for k in KS:
            out = {"plain plug-in": [], "transfer-informed": []}
            for _ in range(a.draws):
                cal = rng.choice(T, size=k, replace=False)
                rest = np.setdiff1d(T, cal)
                sc = sT[cal]
                for name in out:
                    chosen = None
                    for f in FR:
                        tau = tau_at(sc, f)
                        dl = dloss(cal, tau, sc)
                        ub = betting_ucb_plugin(dl, a.delta) if name == "plain plug-in" else betting_ucb_tib(dl, prior[f][0], prior[f][1], NEFF, a.delta)
                        if ub > tol:
                            break
                        chosen = f
                    if chosen is None:
                        out[name].append((0.0, 0.0, False))
                    else:
                        tau = tau_at(sc, chosen)
                        e = sT[rest] > tau
                        loss = float(dloss(rest, tau, sT[rest]).mean())
                        sav = 1 - float((d.c_cheap[rest] + np.where(e, d.c_exp[rest], 0)).sum() / d.c_exp[rest].sum())
                        out[name].append((loss * 100, sav, True))
            for name, v in out.items():
                v = np.array(v, float)
                L.append(f"| {target} | {tol * 100:.0f} | {k} | {name} | {v[:, 0].mean():+.2f} | {v[:, 1].mean():+.1%} | {(v[:, 0] > tol * 100).mean():.0%} | {v[:, 2].mean():.0%} |")
    print(target, "done", flush=True)
L.append(f"\nelapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
