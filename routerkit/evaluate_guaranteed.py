"""Guaranteed versus plain thresholds with ranking C, calibration on all training queries (reproduces the "full" rows of lrb_x17.py). Usage:
python -m routerkit.evaluate_guaranteed --config configs/lrb_gpt5.toml --seeds 0,1 --out runs/lrb/evalguar_<TS>.md   (refuses to overwrite --out)
"""
import argparse
import os
import sys

import numpy as np
from sklearn.model_selection import KFold

from .config import Config
from .data import load_lrb_pair
from .guarantee import choose_guaranteed
from .ranking import rank_scores

RULES = ("plain", "betting")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default=None, help="comma separated; default = config seeds")
    ap.add_argument("--delta", type=float, default=0.1)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit("exists")
    cfg = Config.load(a.config)
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else cfg.seeds
    d = load_lrb_pair(cfg.compact, cfg.features, cfg.cheap, cfg.expensive)
    n = len(d)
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
            for r in RULES:
                esc = np.zeros(n, int)
                for te, tr, s_te, s_tr in store:
                    th = choose_guaranteed(s_tr, d.s_cheap[tr], d.s_exp[tr], d.c_cheap[tr], d.c_exp[tr], tol=t, delta=a.delta, rule=r)
                    esc[te] = 2 if th.tau is None else (s_te > th.tau).astype(int)
                acc = np.where(esc >= 1, d.s_exp, d.s_cheap).mean()
                cost = np.where(esc == 2, d.c_exp, d.c_cheap + np.where(esc == 1, d.c_exp, 0)).sum()
                res[(t, r)].append(((d.s_exp.mean() - acc) * 100, 1 - cost / d.c_exp.sum()))
    L = [f"# routerkit guaranteed calibration: {cfg.cheap} -> {cfg.expensive}, ranking C, delta {a.delta}, seeds {seeds}", "",
         "| target (pts) | rule | realised loss (pts) | saving | violation rate |", "|---|---|---|---|---|"]
    for t in cfg.tolerances:
        for r in RULES:
            v = np.array(res[(t, r)])
            L.append(f"| {t * 100:.0f} | {r} | {v[:, 0].mean():+.2f} | {v[:, 1].mean():+.1%} | {(v[:, 0] > t * 100).mean():.0%} |")
    text = "\n".join(L)
    print(text)
    open(a.out, "x", encoding="utf8").write(text)


if __name__ == "__main__":
    main()
