"""X16: betting confidence bound versus empirical Bernstein for the risk-controlled threshold (in-distribution calibration sizes). Built from lrb_x15b.py. See CARDS.md card X16.

Usage: python experiments/lrb_x15.py --feat runs/lrb/logprob_qwen3-8b_20261024_154017.jsonl --out runs/lrb/x15_<TS>.md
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

TOL, DELTA, KS, DRAWS, MARGIN = 0.05, 0.1, [25, 50, 100, 200], 30, 0.015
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
Sc, Cc, Pc, Tc, Se, Ce = A.T[:6]
CEF = np.maximum(Ce, 1e-4)
ds = np.array([f"{k[0]}/{k[1]}" for k in keys])
names = sorted(set(ds))
wrong = (Sc < 0.5).astype(int)
exp_right = (Se >= 0.5).astype(int)
onehot = np.stack([(ds == d).astype(float) for d in names], 1)
length = np.stack([np.log1p(Tc), np.log1p(Pc)], 1)
COLS = np.hstack([length, F])


def zall(ref_by_ds):
    Z = np.zeros((n, COLS.shape[1]))
    for d in names:
        m = ds == d
        ref = ref_by_ds[d]
        mu, sd = COLS[ref].mean(0), COLS[ref].std(0) + 1e-9
        Z[m] = np.clip((COLS[m] - mu) / sd, -5, 5)
    return Z


def zmat(cols, tr_idx):
    Z = np.zeros((n, cols.shape[1]))
    trm = np.zeros(n, bool)
    trm[tr_idx] = True
    for d in names:
        m = ds == d
        mu, sd = cols[trm & m].mean(0), cols[trm & m].std(0) + 1e-9
        Z[m] = np.clip((cols[m] - mu) / sd, -5, 5)
    return Z


def scoreC_lodo(tr_idx, te_idx):
    ref = {}
    for d in names:
        m = np.where(ds == d)[0]
        inter = np.intersect1d(m, tr_idx)
        ref[d] = inter if len(inter) > 5 else m
    X = zall(ref)
    p = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr_idx], wrong[tr_idx]).predict_proba(X[te_idx])[:, 1]
    rid = Ridge(alpha=1.0).fit(length[tr_idx], np.log(CEF[tr_idx]))
    smear = np.mean(np.exp(np.log(CEF[tr_idx]) - rid.predict(length[tr_idx])))
    chat = np.exp(rid.predict(length[te_idx])) * smear
    trw = tr_idx[wrong[tr_idx] == 1]
    r = LogisticRegression(C=1.0, max_iter=3000).fit(X[trw], exp_right[trw]).predict_proba(X[te_idx])[:, 1]
    return p * r / chat


def scoreC_in(tr_idx, te_idx):
    X = np.hstack([onehot, zmat(length, tr_idx), zmat(F, tr_idx)])
    p = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr_idx], wrong[tr_idx]).predict_proba(X[te_idx])[:, 1]
    Xc = np.hstack([onehot, zmat(length, tr_idx)])
    rid = Ridge(alpha=1.0).fit(Xc[tr_idx], np.log(CEF[tr_idx]))
    smear = np.mean(np.exp(np.log(CEF[tr_idx]) - rid.predict(Xc[tr_idx])))
    chat = np.exp(rid.predict(Xc[te_idx])) * smear
    trw = tr_idx[wrong[tr_idx] == 1]
    r = LogisticRegression(C=1.0, max_iter=3000).fit(X[trw], exp_right[trw]).predict_proba(X[te_idx])[:, 1]
    return p * r / chat


def eb_ucb(d):
    k = len(d)
    if k < 3:
        return np.inf
    var = d.var(ddof=1)
    return d.mean() + np.sqrt(2 * var * np.log(2 / DELTA) / k) + 7 * np.log(2 / DELTA) * 2 / (3 * (k - 1))


def betting_ucb(d):
    """Upper confidence bound on the mean of d in {-1,0,1} via a betting test (fixed grid of bets, union bound)."""
    y = (1.0 - d) / 2.0
    cs = np.arange(1, 9) / 10.0
    thr = np.log(len(cs) / DELTA)
    lo, hi = 0.0, 1.0
    for _ in range(18):
        m = (lo + hi) / 2
        lam = cs / max(m, 1e-9)
        logk = np.log1p(lam[:, None] * (y[None, :] - m)).sum(1)
        if logk.max() >= thr:
            lo = m
        else:
            hi = m
    return 1.0 - 2.0 * lo


def choose(score, idx, rule):
    """cheapest threshold whose loss criterion is within the tolerance; None = call gpt-5 only (zero loss)."""
    best = (Ce[idx].mean(), None)
    cands = np.concatenate([[-np.inf], np.unique(score)])
    if rule == "betting" and len(cands) > 60:
        cands = np.concatenate([[-np.inf], np.unique(np.quantile(score, np.linspace(0, 1, 60)))])
    for t in cands:
        e = score > t
        d = Se[idx] - np.where(e, Se[idx], Sc[idx])
        crit = d.mean() if rule in ("plain", "margin") else (eb_ucb(d) if rule == "risk" else betting_ucb(d))
        lim = TOL - MARGIN if rule == "margin" else TOL
        if crit <= lim:
            cost = (Cc[idx] + np.where(e, Ce[idx], 0)).mean()
            if cost < best[0]:
                best = (cost, t)
    return best[1]


def realise(score, idx, thr):
    if thr is None:
        return 0.0, 0.0
    e = score > thr
    loss = (Se[idx] - np.where(e, Se[idx], Sc[idx])).mean() * 100
    cost = (Cc[idx] + np.where(e, Ce[idx], 0)).sum()
    return loss, 1 - cost / Ce[idx].sum()


RULES = ["plain", "margin", "risk", "betting"]
SIZES, SUBDRAWS = [100, 200, 400, 800, 1600], 6
res = {(m, r): [[] for _ in range(SUBDRAWS)] for m in SIZES + ["full"] for r in RULES}
rng = np.random.default_rng(1)
for seed in [0, 1]:
    fold = np.zeros(n, int)
    for d in names:
        ii = np.where(ds == d)[0]
        for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(ii)):
            fold[ii[te]] = f
    store = []
    for f in range(5):
        te_idx, tr_idx = np.where(fold == f)[0], np.where(fold != f)[0]
        s_te = scoreC_in(tr_idx, te_idx)
        s_tr = np.zeros(len(tr_idx))
        for itr, ite in KFold(4, shuffle=True, random_state=seed + 100).split(tr_idx):
            s_tr[ite] = scoreC_in(tr_idx[itr], tr_idx[ite])
        store.append((te_idx, tr_idx, s_te, s_tr))
    for m in SIZES + ["full"]:
        for j in range(SUBDRAWS if m != "full" else 1):
            decs = {r: np.zeros(n, int) for r in RULES}
            for te_idx, tr_idx, s_te, s_tr in store:
                if m == "full":
                    sub = np.arange(len(tr_idx))
                else:
                    sub = rng.choice(len(tr_idx), size=min(m, len(tr_idx)), replace=False)
                for r in RULES:
                    thr = choose(s_tr[sub], tr_idx[sub], r)
                    decs[r][te_idx] = 2 if thr is None else (s_te > thr).astype(int)
            for r in RULES:
                e = decs[r]
                acc = np.where(e >= 1, Se, Sc).mean()
                cost = np.where(e == 2, Ce, Cc + np.where(e == 1, Ce, 0)).sum()
                res[(m, r)][j].append(((Se.mean() - acc) * 100, 1 - cost / Ce.sum()))
    print("seed", seed, "done", flush=True)

L = [f"# X16: calibration size needed by the risk-controlled thresholds (empirical Bernstein vs betting) (target loss {TOL * 100:.0f} points, delta {DELTA}); run {time.strftime('%Y-%m-%d %H:%M')}\n",
     "Calibration queries are random subsets (size m) of each outer fold's training queries (in-distribution), thresholds evaluated on the held-out fold, pooled over the five folds; 2 fold-seeds x 20 subset draws (the full row uses all training queries). Violation = pooled held-out loss above 5.0 points.\n",
     "| m | rule | realised loss (pts) mean | saving mean | violation rate |", "|---|---|---|---|---|"]
for m in SIZES + ["full"]:
    for r in RULES:
        vals = [x for d in res[(m, r)] for x in d]
        if not vals:
            continue
        v = np.array(vals)
        L.append(f"| {m} | {r} | {v[:, 0].mean():+.2f} | {v[:, 1].mean():+.1%} | {(v[:, 0] > TOL * 100).mean():.0%} |")
L.append(f"\nelapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
