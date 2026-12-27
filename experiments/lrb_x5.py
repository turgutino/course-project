"""X5: sensitivity of the honest savings to the price of the cheap model (gpt-5 pair). CPU only. See CARDS.md card X5.

Usage: python experiments/lrb_x5.py --feat runs/lrb/logprob_qwen3-8b_20261024_154017.jsonl --out runs/lrb/x5_<TS>.md
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold

import lrb_honest2 as H

SCALES, TOLS, SEEDS = [0.1, 1.0, 3.0, 10.0, 30.0], [0.02, 0.05], [0, 1, 2]
ap = argparse.ArgumentParser()
ap.add_argument("--feat", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
if os.path.exists(a.out):
    sys.exit("exists")
t0 = time.time()
feat = {}
for l in open(a.feat, encoding="utf8"):
    r = json.loads(l)
    if "error" not in r:
        feat[(r["dataset"], r["split"], r["index"])] = r
keys, A, F = H.load_pair("gpt-5", feat)
n = len(keys)
Sc, Cc0, Pc, Tc, Se, Ce = A.T[:6]
CEF = np.maximum(Ce, 1e-4)
ds = np.array([f"{k[0]}/{k[1]}" for k in keys])
names = sorted(set(ds))
wrong = (Sc < 0.5).astype(int)
exp_right = (Se >= 0.5).astype(int)
onehot = np.stack([(ds == d).astype(float) for d in names], 1)
length = np.stack([np.log1p(Tc), np.log1p(Pc)], 1)
lp = np.log1p(Pc)[:, None]


def zmat(cols, tr_idx):
    Z = np.zeros((n, cols.shape[1]))
    trm = np.zeros(n, bool)
    trm[tr_idx] = True
    for d in names:
        m = ds == d
        mu, sd = cols[trm & m].mean(0), cols[trm & m].std(0) + 1e-9
        Z[m] = np.clip((cols[m] - mu) / sd, -5, 5)
    return Z


def score_cascade(tr_idx, te_idx):
    X = np.hstack([onehot, zmat(length, tr_idx), zmat(F, tr_idx)])
    p = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr_idx], wrong[tr_idx]).predict_proba(X[te_idx])[:, 1]
    Xc = np.hstack([onehot, zmat(length, tr_idx)])
    rid = Ridge(alpha=1.0).fit(Xc[tr_idx], np.log(CEF[tr_idx]))
    smear = np.mean(np.exp(np.log(CEF[tr_idx]) - rid.predict(Xc[tr_idx])))
    chat = np.exp(rid.predict(Xc[te_idx])) * smear
    trw = tr_idx[wrong[tr_idx] == 1]
    r = LogisticRegression(C=1.0, max_iter=3000).fit(X[trw], exp_right[trw]).predict_proba(X[te_idx])[:, 1]
    return p * r / chat


def score_direct(tr_idx, te_idx):
    X = onehot
    p = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr_idx], wrong[tr_idx]).predict_proba(X[te_idx])[:, 1]
    Xc = np.hstack([onehot, lp])
    rid = Ridge(alpha=1.0).fit(Xc[tr_idx], np.log(CEF[tr_idx]))
    smear = np.mean(np.exp(np.log(CEF[tr_idx]) - rid.predict(Xc[tr_idx])))
    chat = np.exp(rid.predict(Xc[te_idx])) * smear
    trw = tr_idx[wrong[tr_idx] == 1]
    r = LogisticRegression(C=1.0, max_iter=3000).fit(X[trw], exp_right[trw]).predict_proba(X[te_idx])[:, 1]
    return p * r / chat


def outcome(mode, e, idx, Cc):
    """cascade: e = escalate after the cheap run (cheap always paid); direct: e = gpt-5 only, otherwise cheap only."""
    acc = np.where(e, Se[idx], Sc[idx]).mean()
    if mode == "cascade":
        cost = (Cc[idx] + np.where(e, Ce[idx], 0)).sum()
    else:
        cost = np.where(e, Ce[idx], Cc[idx]).sum()
    return acc, cost


def honest(mode, scorer, Cc, seed, tol):
    fold = np.zeros(n, int)
    for d in names:
        ii = np.where(ds == d)[0]
        for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(ii)):
            fold[ii[te]] = f
    dec = np.zeros(n, int)      # 0 no escalation, 1 escalate, 2 gpt-5 only (fallback)
    for f in range(5):
        te_idx, tr_idx = np.where(fold == f)[0], np.where(fold != f)[0]
        s_te = scorer(tr_idx, te_idx)
        s_tr = np.zeros(len(tr_idx))
        for itr, ite in KFold(4, shuffle=True, random_state=seed + 100).split(tr_idx):
            s_tr[ite] = scorer(tr_idx[itr], tr_idx[ite])
        acc_e_tr = Se[tr_idx].mean()
        cand = []
        for t in np.concatenate([[-np.inf], np.unique(np.quantile(s_tr, np.linspace(0, 1, 201))), [np.inf]]):
            acc, cost = outcome(mode, s_tr > t, tr_idx, Cc)
            cand.append((acc, cost / len(tr_idx), t))
        cand.append((acc_e_tr, Ce[tr_idx].mean(), None))
        best = min([c for c in cand if c[0] >= acc_e_tr - tol], key=lambda c: c[1])
        dec[te_idx] = 2 if best[2] is None else (s_te > best[2]).astype(int)
    e1 = dec == 1
    acc = np.where(dec >= 1, Se, Sc).mean()
    cost = np.where(dec == 2, Ce, (Cc + np.where(e1, Ce, 0)) if mode == "cascade" else np.where(e1, Ce, Cc)).sum()
    return (Se.mean() - acc) * 100, 1 - cost / Ce.sum()


L = [f"# X5: sensitivity to the cheap model's price (Qwen3-8B -> gpt-5, {n} queries, 3 fold-seeds); run {time.strftime('%Y-%m-%d %H:%M')}\n",
     "Scale s multiplies the cheap model's per-query cost; savings are measured against always-gpt-5 at its real cost. Cell = realised accuracy loss (points) / realised saving (mean over seeds).\n",
     "| cheap cost scale | always-cheap cost / gpt-5 cost | router | tol 2 pts | tol 5 pts |", "|---|---|---|---|---|"]
for s in SCALES:
    Cc = Cc0 * s
    for mode, scorer, label in (("cascade", score_cascade, "cascade ranking C (cheap always paid)"), ("direct", score_direct, "direct dataset-only router")):
        cells = []
        for tol in TOLS:
            v = np.array([honest(mode, scorer, Cc, seed, tol) for seed in SEEDS])
            cells.append(f"{v[:, 0].mean():+.2f} / {v[:, 1].mean():+.1%}")
        L.append(f"| {s:g}x | {Cc.sum() / Ce.sum():.1%} | {label} | {cells[0]} | {cells[1]} |")
    print("scale", s, "done", flush=True)
L.append(f"\nelapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
