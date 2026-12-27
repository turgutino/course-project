"""Honest evaluation of the A / B / C rankings (reproduces lrb_q8.py). Usage:
python -m routerkit.evaluate_ranked --config configs/lrb_gpt5.toml --out runs/lrb/evalranked_<TS>.md   (refuses to overwrite --out)
"""
import argparse
import os
import sys

import numpy as np
from sklearn.model_selection import KFold

from .calibrate import choose_threshold
from .config import Config
from .data import PairData, load_lrb_pair
from .policy import apply_threshold
from .ranking import RANKINGS, rank_scores


def honest_eval_ranked(d: PairData, tolerances, seeds, outer_folds=5, inner_folds=4, n_grid=301):
    n = len(d)
    out = {(k, t): {"saving": [], "shortfall_points": []} for k in RANKINGS for t in tolerances}
    for seed in seeds:
        fold = np.zeros(n, int)
        for t in np.unique(d.tasks):
            ii = np.where(d.tasks == t)[0]
            for f, (_, te) in enumerate(KFold(outer_folds, shuffle=True, random_state=seed).split(ii)):
                fold[ii[te]] = f
        esc = {(k, t): np.zeros(n, int) for k in RANKINGS for t in tolerances}
        for f in range(outer_folds):
            te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
            s_te = rank_scores(d, tr, te)
            s_tr = {k: np.zeros(len(tr)) for k in RANKINGS}
            for itr, ite in KFold(inner_folds, shuffle=True, random_state=seed + 100).split(tr):
                sc = rank_scores(d, tr[itr], tr[ite])
                for k in RANKINGS:
                    s_tr[k][ite] = sc[k]
            for k in RANKINGS:
                for t in tolerances:
                    th = choose_threshold(s_tr[k], d.s_cheap[tr], d.s_exp[tr], d.c_cheap[tr], d.c_exp[tr], tol=t, n_grid=n_grid)
                    esc[(k, t)][te] = apply_threshold(s_te[k], th)
        for (k, t), e in esc.items():
            acc = np.where(e >= 1, d.s_exp, d.s_cheap).mean()
            cost = np.where(e == 2, d.c_exp, d.c_cheap + np.where(e == 1, d.c_exp, 0)).sum()
            out[(k, t)]["saving"].append(1 - cost / d.c_exp.sum())
            out[(k, t)]["shortfall_points"].append((d.s_exp.mean() - acc) * 100)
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
    res = honest_eval_ranked(d, cfg.tolerances, cfg.seeds, cfg.outer_folds, cfg.inner_folds)
    L = [f"# routerkit ranked evaluation: {cfg.cheap} -> {cfg.expensive}", f"{len(d)} queries, seeds {cfg.seeds}; always-expensive accuracy {d.s_exp.mean():.4f}, always-cheap {d.s_cheap.mean():.4f}\n",
         "| ranking | tol (pts) | realised shortfall (pts) | realised saving mean +- sd |", "|---|---|---|---|"]
    for k in RANKINGS:
        for t in cfg.tolerances:
            sv, sh = np.array(res[(k, t)]["saving"]), np.array(res[(k, t)]["shortfall_points"])
            L.append(f"| {k} | {t * 100:.0f} | {sh.mean():+.2f} | {sv.mean():+.1%} +- {sv.std():.1%} |")
    text = "\n".join(L)
    print(text)
    open(a.out, "x", encoding="utf8").write(text)


if __name__ == "__main__":
    main()
