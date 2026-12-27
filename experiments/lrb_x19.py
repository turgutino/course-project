"""X19: is 'cheap right, gpt-5 wrong' predictable from the cheap model's own features? See CARDS.md card X19.

Usage (course-project folder, no python -I): python experiments/lrb_x19.py --config configs/lrb_gpt5.toml --out runs/lrb/x19_<TS>.md
"""
import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from routerkit.config import Config
from routerkit.data import load_lrb_pair
from routerkit.ranking import task_onehot
from routerkit.signals import zscore_by_task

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
cr, er = d.s_cheap >= 0.5, d.s_exp >= 0.5
u = (cr & ~er).astype(int)                 # cheap right, expensive wrong
v = (~cr & er).astype(int)                 # cheap wrong, expensive right
tasks = np.unique(d.tasks)
onehot = task_onehot(d)
length = np.stack([np.log1p(d.cheap_tokens), np.log1p(d.prompt_tokens)], 1)


def design(variant, tr):
    if variant == "task prior":
        return onehot
    zf = zscore_by_task(d.feats, d.tasks, tr)
    if variant == "V3 probabilities":
        return zf
    return np.hstack([onehot, zscore_by_task(length, d.tasks, tr), zf])      # V5


VARS = ["task prior", "V3 probabilities", "V5 all"]
auc = {(v_, t): [] for v_ in VARS for t in list(tasks) + ["all"]}
lift = {v_: [] for v_ in VARS}
for seed in cfg.seeds:
    fold = np.zeros(n, int)
    for t in tasks:
        ii = np.where(d.tasks == t)[0]
        for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(ii)):
            fold[ii[te]] = f
    for var in VARS:
        oof = np.zeros(n)
        for f in range(5):
            te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
            X = design(var, tr)
            oof[te] = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr], u[tr]).predict_proba(X[te])[:, 1]
        auc[(var, "all")].append(roc_auc_score(u, oof))
        for t in tasks:
            m = d.tasks == t
            auc[(var, t)].append(roc_auc_score(u[m], oof[m]) if 0 < u[m].sum() < m.sum() else np.nan)
        top = oof >= np.quantile(oof, 0.9)
        lift[var].append(u[top].mean() / u.mean())
    print("seed", seed, "done", flush=True)

L = [f"# X19: predicting 'cheap right, expensive wrong' ({cfg.cheap} vs {cfg.expensive}; {n} queries; seeds {cfg.seeds}); run {time.strftime('%Y-%m-%d %H:%M')}", "",
     f"Share cheap right & expensive wrong: {u.mean():.1%} of queries (expensive right & cheap wrong: {v.mean():.1%}). Always-expensive accuracy {d.s_exp.mean():.3f}; perfect selector between the two answers would reach {np.maximum(d.s_cheap, d.s_exp).mean():.3f}.", "",
     "| task | queries | cheap right & expensive wrong | expensive right & cheap wrong |", "|---|---|---|---|"]
for t in tasks:
    m = d.tasks == t
    L.append(f"| {t} | {m.sum()} | {u[m].mean():.1%} | {v[m].mean():.1%} |")
L += ["", "Cross-fitted AUROC for u = cheap right & expensive wrong (mean +- sd over seeds):", "", "| scope | " + " | ".join(VARS) + " |", "|---|" + "---|" * len(VARS)]
for t in ["all"] + list(tasks):
    L.append(f"| {t} | " + " | ".join(f"{np.nanmean(auc[(var, t)]):.3f} +- {np.nanstd(auc[(var, t)]):.3f}" for var in VARS) + " |")
L += ["", "Lift: share of u in the top decile of the score divided by the overall share (1.0 = no information):", ""]
L += ["| " + " | ".join(VARS) + " |", "|" + "---|" * len(VARS), "| " + " | ".join(f"{np.mean(lift[var]):.2f}" for var in VARS) + " |"]
L.append(f"\nelapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
