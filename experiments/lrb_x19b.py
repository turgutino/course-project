"""X19b: among queries where the cheap model is right, can its own features predict that gpt-5 is wrong? See CARDS.md card X19 (follow-up).

Usage (course-project folder, no python -I): python experiments/lrb_x19b.py --config configs/lrb_gpt5.toml --out runs/lrb/x19b_<TS>.md
"""
import argparse
import os
import sys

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
cfg = Config.load(a.config)
D = load_lrb_pair(cfg.compact, cfg.features, cfg.cheap, cfg.expensive)
keep = np.where(D.s_cheap >= 0.5)[0]                         # cheap right
tasks_all = D.tasks[keep]
y = (D.s_exp[keep] < 0.5).astype(int)                         # gpt-5 wrong
F = D.feats[keep]
tasks = np.unique(tasks_all)
onehot = np.stack([(tasks_all == t).astype(float) for t in tasks], 1)
n = len(keep)
VARS = ["task prior", "V3 probabilities", "V5 all"]
auc = {(v, t): [] for v in VARS for t in list(tasks) + ["all"]}
for seed in cfg.seeds:
    fold = np.zeros(n, int)
    for t in tasks:
        ii = np.where(tasks_all == t)[0]
        for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(ii)):
            fold[ii[te]] = f
    for var in VARS:
        oof = np.zeros(n)
        for f in range(5):
            te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
            zf = zscore_by_task(F, tasks_all, tr)
            X = onehot if var == "task prior" else (zf if var == "V3 probabilities" else np.hstack([onehot, zf]))
            oof[te] = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        auc[(var, "all")].append(roc_auc_score(y, oof))
        for t in tasks:
            m = tasks_all == t
            auc[(var, t)].append(roc_auc_score(y[m], oof[m]) if 0 < y[m].sum() < m.sum() else np.nan)
L = [f"# X19b: among cheap-right queries ({n}), predict gpt-5 wrong (rate {y.mean():.1%}); seeds {cfg.seeds}", "", "| scope | queries | gpt-5 wrong | " + " | ".join(VARS) + " |", "|---|---|---|" + "---|" * len(VARS)]
for t in ["all"] + list(tasks):
    m = np.ones(n, bool) if t == "all" else tasks_all == t
    L.append(f"| {t} | {m.sum()} | {y[m].mean():.1%} | " + " | ".join(f"{np.nanmean(auc[(v, t)]):.3f} +- {np.nanstd(auc[(v, t)]):.3f}" for v in VARS) + " |")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
