"""X24: benefit-regression baseline (D, E) versus ranking C (and A) under the honest protocol. See CARDS.md card X24.

Usage (course-project folder, no python -I): python experiments/lrb_x24.py --config configs/lrb_gpt5.toml --out runs/lrb/x24_<TS>.md
"""
import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from routerkit.calibrate import choose_threshold
from routerkit.config import Config
from routerkit.data import PairData, load_lrb_pair
from routerkit.policy import apply_threshold
from routerkit.ranking import _length, rank_scores, task_onehot
from routerkit.signals import zscore_by_task

NAMES = ["A: P(wrong)", "C: P(wrong) x P(E right) / cost", "D: benefit regression", "E: benefit regression / cost"]


def scores_all(d: PairData, fit_idx, score_idx, cost_floor=1e-4):
    base = rank_scores(d, fit_idx, score_idx)
    fit_idx = np.asarray(fit_idx)
    score_idx = np.asarray(score_idx)
    onehot = task_onehot(d)
    X = np.hstack([onehot, zscore_by_task(_length(d), d.tasks, fit_idx), zscore_by_task(d.feats, d.tasks, fit_idx)])
    benefit = d.s_exp - d.s_cheap
    ben = Ridge(alpha=1.0).fit(X[fit_idx], benefit[fit_idx]).predict(X[score_idx])
    cef = np.maximum(d.c_exp, cost_floor)
    Xc = np.hstack([onehot, zscore_by_task(_length(d), d.tasks, fit_idx)])
    rid = Ridge(alpha=1.0).fit(Xc[fit_idx], np.log(cef[fit_idx]))
    smear = np.mean(np.exp(np.log(cef[fit_idx]) - rid.predict(Xc[fit_idx])))
    chat = np.exp(rid.predict(Xc[score_idx])) * smear
    return {NAMES[0]: base["A"], NAMES[1]: base["C"], NAMES[2]: ben, NAMES[3]: np.maximum(ben, 1e-4) / chat}


ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
if os.path.exists(a.out):
    sys.exit("exists")
t0 = time.time()
cfg = Config.load(a.config)
d = load_lrb_pair(cfg.compact, cfg.features, cfg.cheap, cfg.expensive)
n = len(d)
TOLS = cfg.tolerances
res = {(k, t): {"save": [], "short": []} for k in NAMES for t in TOLS}
for seed in cfg.seeds:
    fold = np.zeros(n, int)
    for task in np.unique(d.tasks):
        ii = np.where(d.tasks == task)[0]
        for f, (_, te) in enumerate(KFold(cfg.outer_folds, shuffle=True, random_state=seed).split(ii)):
            fold[ii[te]] = f
    esc = {(k, t): np.zeros(n, int) for k in NAMES for t in TOLS}
    for f in range(cfg.outer_folds):
        te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
        s_te = scores_all(d, tr, te)
        s_tr = {k: np.zeros(len(tr)) for k in NAMES}
        for itr, ite in KFold(cfg.inner_folds, shuffle=True, random_state=seed + 100).split(tr):
            sc = scores_all(d, tr[itr], tr[ite])
            for k in NAMES:
                s_tr[k][ite] = sc[k]
        for k in NAMES:
            for t in TOLS:
                th = choose_threshold(s_tr[k], d.s_cheap[tr], d.s_exp[tr], d.c_cheap[tr], d.c_exp[tr], tol=t, n_grid=301)
                esc[(k, t)][te] = apply_threshold(s_te[k], th)
    for (k, t), e in esc.items():
        acc = np.where(e >= 1, d.s_exp, d.s_cheap).mean()
        cost = np.where(e == 2, d.c_exp, d.c_cheap + np.where(e == 1, d.c_exp, 0)).sum()
        res[(k, t)]["save"].append(1 - cost / d.c_exp.sum())
        res[(k, t)]["short"].append((d.s_exp.mean() - acc) * 100)
    print("seed", seed, "done", flush=True)
L = [f"# X24: benefit-regression baseline versus ranking C ({cfg.cheap} -> {cfg.expensive}, {n} queries, seeds {cfg.seeds}); run {time.strftime('%Y-%m-%d %H:%M')}", "",
     "| ranking | tol (pts) | realised shortfall (pts) | realised saving mean +- sd |", "|---|---|---|---|"]
for k in NAMES:
    for t in TOLS:
        sv, sh = np.array(res[(k, t)]["save"]), np.array(res[(k, t)]["short"])
        L.append(f"| {k} | {t * 100:.0f} | {sh.mean():+.2f} | {sv.mean():+.1%} +- {sv.std():.1%} |")
L.append(f"\nelapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
