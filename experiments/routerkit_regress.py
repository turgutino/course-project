"""P1 regression: reproduce the Q1 row 'V3 probability, gpt-5' (realised saving 9.4 / 18.5 / 35.0% at 1 / 2 / 5 points) with routerkit instead of
the inline code of lrb_honest2.py. See CARDS.md card P1.
Usage: python experiments/routerkit_regress.py --feat runs/lrb/logprob_qwen3-8b_20261024_154017.jsonl --out runs/lrb/regress_<TS>.md
"""
import argparse
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.model_selection import KFold

import lrb_honest2 as H
from routerkit import CrossFitWrongness, apply_threshold, choose_threshold

SEEDS, TOLS = [0, 1, 2, 3, 4], [0.01, 0.02, 0.05]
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


def zmat(cols, tr_idx):
    Z = np.zeros((n, cols.shape[1]))
    trm = np.zeros(n, bool)
    trm[tr_idx] = True
    for d in names:
        m = ds == d
        mu, sd = cols[trm & m].mean(0), cols[trm & m].std(0) + 1e-9
        Z[m] = np.clip((cols[m] - mu) / sd, -5, 5)
    return Z


save = {t: [] for t in TOLS}
for seed in SEEDS:
    fold = np.zeros(n, int)
    for d in names:
        ii = np.where(ds == d)[0]
        for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(ii)):
            fold[ii[te]] = f
    esc = {t: np.zeros(n, int) for t in TOLS}
    for f in range(5):
        te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
        X = zmat(F, tr)                                               # features normalised per dataset on the training part
        p_te = CrossFitWrongness().fit(X[tr], wrong[tr]).predict(X[te])
        p_tr = np.zeros(len(tr))
        for itr, ite in KFold(4, shuffle=True, random_state=seed + 100).split(tr):
            Xi = zmat(F, tr[itr])
            p_tr[ite] = CrossFitWrongness().fit(Xi[tr[itr]], wrong[tr[itr]]).predict(Xi[tr[ite]])
        for t in TOLS:
            th = choose_threshold(p_tr, Sc[tr], Se[tr], Cc[tr], Ce[tr], tol=t, n_grid=201)
            esc[t][te] = apply_threshold(p_te, th)
    for t in TOLS:
        e = esc[t]
        cost = np.where(e == 2, Ce, Cc + np.where(e == 1, Ce, 0)).sum()
        save[t].append(1 - cost / Ce.sum())
ref = {0.01: 0.094, 0.02: 0.185, 0.05: 0.350}
L = ["# P1 regression: routerkit vs lrb_honest2.py (V3 probability, gpt-5)\n", "| tol (pts) | routerkit saving mean (5 seeds) | Q1 table | difference (pts) |", "|---|---|---|---|"]
for t in TOLS:
    m = float(np.mean(save[t]))
    L.append(f"| {t * 100:.0f} | {m:.1%} | {ref[t]:.1%} | {(m - ref[t]) * 100:+.1f} |")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
