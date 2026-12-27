"""Honest evaluation harness (the protocol of lrb_honest2.py): cross-fitted scores, threshold chosen on training data only,
realised accuracy and cost saving on held-out folds, several fold seeds.

Usage: python -m routerkit.evaluate --config configs/lrb_gpt5.toml --out runs/lrb/eval_<TS>.md   (refuses to overwrite --out)
"""
import argparse
import os
import sys

import numpy as np
from sklearn.model_selection import KFold

from .calibrate import choose_threshold
from .config import Config
from .data import PairData, load_lrb_pair
from .estimators import CrossFitWrongness
from .policy import apply_threshold
from .signals import zscore_by_task


def honest_eval(d: PairData, tolerances, seeds, outer_folds=5, inner_folds=4):
    """Returns {tol: {"saving": [per seed], "shortfall_points": [per seed]}} for the P(cheap wrong)-ranked cascade."""
    n = len(d)
    wrong = (d.s_cheap < 0.5).astype(int)
    out = {t: {"saving": [], "shortfall_points": []} for t in tolerances}
    for seed in seeds:
        fold = np.zeros(n, int)
        for t in np.unique(d.tasks):
            ii = np.where(d.tasks == t)[0]
            for f, (_, te) in enumerate(KFold(outer_folds, shuffle=True, random_state=seed).split(ii)):
                fold[ii[te]] = f
        esc = {t: np.zeros(n, int) for t in tolerances}
        for f in range(outer_folds):
            te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
            X = zscore_by_task(d.feats, d.tasks, tr)
            p_te = CrossFitWrongness().fit(X[tr], wrong[tr]).predict(X[te])
            p_tr = np.zeros(len(tr))
            for itr, ite in KFold(inner_folds, shuffle=True, random_state=seed + 100).split(tr):
                Xi = zscore_by_task(d.feats, d.tasks, tr[itr])
                p_tr[ite] = CrossFitWrongness().fit(Xi[tr[itr]], wrong[tr[itr]]).predict(Xi[tr[ite]])
            for t in tolerances:
                th = choose_threshold(p_tr, d.s_cheap[tr], d.s_exp[tr], d.c_cheap[tr], d.c_exp[tr], tol=t)
                esc[t][te] = apply_threshold(p_te, th)
        for t in tolerances:
            e = esc[t]
            acc = np.where(e == 0, d.s_cheap, d.s_exp).mean()
            cost = np.where(e == 2, d.c_exp, d.c_cheap + np.where(e == 1, d.c_exp, 0)).sum()
            out[t]["saving"].append(1 - cost / d.c_exp.sum())
            out[t]["shortfall_points"].append((d.s_exp.mean() - acc) * 100)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit("exists")
    cfg = Config.load(a.config)
    d = load_lrb_pair(cfg.compact, cfg.features, cfg.cheap, cfg.expensive)
    res = honest_eval(d, cfg.tolerances, cfg.seeds, cfg.outer_folds, cfg.inner_folds)
    L = [f"# routerkit honest evaluation: {cfg.cheap} -> {cfg.expensive}", f"{len(d)} queries, seeds {cfg.seeds}; always-expensive accuracy {d.s_exp.mean():.4f}, always-cheap {d.s_cheap.mean():.4f}\n",
         "| tol (pts) | realised shortfall (pts) mean | realised saving mean +- sd |", "|---|---|---|"]
    for t in cfg.tolerances:
        sv, sh = np.array(res[t]["saving"]), np.array(res[t]["shortfall_points"])
        L.append(f"| {t * 100:.0f} | {sh.mean():+.2f} | {sv.mean():.1%} +- {sv.std():.1%} |")
    text = "\n".join(L)
    print(text)
    open(a.out, "x", encoding="utf8").write(text)


if __name__ == "__main__":
    main()
