"""Q5: accuracy-cost curves for the gpt-5 cascade from held-out probabilities (seed 0). CPU only. Writes a CSV.

Usage: python experiments/lrb_curves.py --feat runs/lrb/logprob_qwen3-8b_20261024_154017.jsonl --out runs/lrb/curves_<TS>.csv
"""
import argparse
import csv
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

import lrb_honest2 as H

ap = argparse.ArgumentParser()
ap.add_argument("--feat", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
if os.path.exists(a.out):
    sys.exit("exists")
feat = {}
for l in open(a.feat, encoding="utf8"):
    r = json.loads(l)
    if "error" not in r:
        feat[(r["dataset"], r["split"], r["index"])] = r
keys, A, F = H.load_pair("gpt-5", feat)
n = len(keys)
Sc, Cc, Pc, Tc, Se, Ce = A.T[:6]
ds = np.array([f"{k[0]}/{k[1]}" for k in keys])
names = sorted(set(ds))
wrong = (Sc < 0.5).astype(int)
onehot = np.stack([(ds == d).astype(float) for d in names], 1)
length = np.stack([np.log1p(Tc), np.log1p(Pc)], 1)
trunc = F[:, H.PROB_FEATS.index("truncated")]


def zmat(cols, tr_idx):
    Z = np.zeros((n, cols.shape[1]))
    trm = np.zeros(n, bool)
    trm[tr_idx] = True
    for d in names:
        m = ds == d
        mu, sd = cols[trm & m].mean(0), cols[trm & m].std(0) + 1e-9
        Z[m] = np.clip((cols[m] - mu) / sd, -5, 5)
    return Z


designs = {
    "dataset prior": lambda tr: onehot,
    "length": lambda tr: zmat(length, tr),
    "token probabilities": lambda tr: zmat(F, tr),
    "dataset + length + probabilities (V5)": lambda tr: np.hstack([onehot, zmat(length, tr), zmat(F, tr)]),
}
fold = np.zeros(n, int)
for d in names:
    ii = np.where(ds == d)[0]
    for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(ii)):
        fold[ii[te]] = f
tot = Ce.sum()
rows = [("always cheap", 0.0, Cc.sum() / tot, Sc.mean()), ("always expensive", 0.0, 1.0, Se.mean())]
for name, fn in designs.items():
    p = np.zeros(n)
    for f in range(5):
        te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
        X = fn(tr)
        p[te] = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr], wrong[tr]).predict_proba(X[te])[:, 1]
    taus = np.concatenate([[-np.inf], np.unique(np.quantile(p, np.linspace(0, 1, 301))), [np.inf]])
    for t in taus:
        e = p > t
        rows.append((name, float(t), (Cc.sum() + np.where(e, Ce, 0).sum()) / tot, np.where(e, Se, Sc).mean()))
# truncated-flag rule: escalate exactly when the cheap output hit the cap
e = trunc > 0.5
rows.append(("rule: escalate if the 16k cap was hit", 0.5, (Cc.sum() + np.where(e, Ce, 0).sum()) / tot, np.where(e, Se, Sc).mean()))
# random escalation line
for q in np.linspace(0, 1, 21):
    rows.append(("random escalation", float(q), (Cc.sum() + q * Ce.sum()) / tot, (1 - q) * Sc.mean() + q * Se.mean()))
# perfect-knowledge bound: escalate cheapest queries where cheap wrong and expensive right
cand = np.where((Sc < 0.5) & (Se >= 0.5))[0]
cand = cand[np.argsort(Ce[cand])]
cum_c, cum_g = np.cumsum(Ce[cand]), np.cumsum((Se[cand] - Sc[cand]) / n)
for k in range(0, len(cand) + 1, 5):
    c = Cc.sum() + (cum_c[k - 1] if k else 0)
    rows.append(("perfect-knowledge bound", float(k), c / tot, Sc.mean() + (cum_g[k - 1] if k else 0)))
with open(a.out, "x", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["curve", "threshold_or_param", "cost_relative_to_always_expensive", "accuracy"])
    w.writerows(rows)
print("rows", len(rows), "n", n)
