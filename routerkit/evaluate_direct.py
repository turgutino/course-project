"""Honest evaluation of the direct (pre-answer) router (reproduces lrb_x7.py). Usage:
python -m routerkit.evaluate_direct --config configs/lrb_gpt5.toml --emb runs/lrb/emb_qwen3_0.6b_20261024_142750 --out runs/lrb/evaldirect_<TS>.md
"""
import argparse
import os
import sys

import numpy as np
from sklearn.model_selection import KFold

from .config import Config
from .data import load_lrb_pair
from .direct import direct_outcome, direct_scores
from .embeddings import load_embeddings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit("exists")
    cfg = Config.load(a.config)
    d = load_lrb_pair(cfg.compact, cfg.features, cfg.cheap, cfg.expensive)
    E = load_embeddings(a.emb, d.keys)
    n, allidx = len(d), np.arange(len(d))
    cell = {t: {"short": [], "save": []} for t in cfg.tolerances}
    for seed in cfg.seeds:
        fold = np.zeros(n, int)
        for t in np.unique(d.tasks):
            ii = np.where(d.tasks == t)[0]
            for f, (_, te) in enumerate(KFold(cfg.outer_folds, shuffle=True, random_state=seed).split(ii)):
                fold[ii[te]] = f
        dec = {t: np.zeros(n, bool) for t in cfg.tolerances}
        for f in range(cfg.outer_folds):
            te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
            s_te = direct_scores(d, E, tr, te)
            s_tr = np.zeros(len(tr))
            for itr, ite in KFold(cfg.inner_folds, shuffle=True, random_state=seed + 100).split(tr):
                s_tr[ite] = direct_scores(d, E, tr[itr], tr[ite])
            acc_ref = d.s_exp[tr].mean()
            cand = []
            for t in np.concatenate([[-np.inf], np.unique(np.quantile(s_tr, np.linspace(0, 1, 301))), [np.inf]]):
                acc, cost = direct_outcome(d, s_tr > t, tr)
                cand.append((acc, cost, t))
            for tol in cfg.tolerances:
                best = min([c for c in cand if c[0] >= acc_ref - tol], key=lambda c: c[1])
                dec[tol][te] = s_te > best[2]
        for tol in cfg.tolerances:
            acc, cost = direct_outcome(d, dec[tol], allidx)
            cell[tol]["short"].append((d.s_exp.mean() - acc) * 100)
            cell[tol]["save"].append(1 - cost / d.c_exp.sum())
        print("seed", seed, "done", flush=True)
    ref = {0.01: "10.2%", 0.02: "18.5%", 0.05: "42.1%"}
    L = [f"# routerkit direct router: {cfg.cheap} or {cfg.expensive} chosen before answering ({n} queries, seeds {cfg.seeds})", "",
         "| tol (pts) | realised shortfall (pts) | realised saving mean +- sd | X7 reference |", "|---|---|---|---|"]
    for tol in cfg.tolerances:
        sh, sv = np.array(cell[tol]["short"]), np.array(cell[tol]["save"])
        L.append(f"| {tol * 100:.0f} | {sh.mean():+.2f} | {sv.mean():+.1%} +- {sv.std():.1%} | {ref.get(tol, '')} |")
    text = "\n".join(L)
    print(text)
    open(a.out, "x", encoding="utf8").write(text)


if __name__ == "__main__":
    main()
