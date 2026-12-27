"""X12: query-level bootstrap intervals and paired differences for the headline routers (gpt-5 pair). CPU only. See CARDS.md card X12.

Usage: python experiments/lrb_x12.py --feat runs/lrb/logprob_qwen3-8b_20261024_154017.jsonl --out runs/lrb/x12_<TS>.md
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

SEEDS, TOLS, NBOOT = [0, 1, 2], [0.01, 0.02, 0.05], 2000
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


def casc_scores(tr_idx, te_idx):
    X = np.hstack([onehot, zmat(length, tr_idx), zmat(F, tr_idx)])
    p = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr_idx], wrong[tr_idx]).predict_proba(X[te_idx])[:, 1]
    Xc = np.hstack([onehot, zmat(length, tr_idx)])
    rid = Ridge(alpha=1.0).fit(Xc[tr_idx], np.log(CEF[tr_idx]))
    smear = np.mean(np.exp(np.log(CEF[tr_idx]) - rid.predict(Xc[tr_idx])))
    chat = np.exp(rid.predict(Xc[te_idx])) * smear
    trw = tr_idx[wrong[tr_idx] == 1]
    r = LogisticRegression(C=1.0, max_iter=3000).fit(X[trw], exp_right[trw]).predict_proba(X[te_idx])[:, 1]
    return {"A": p, "C": p * r / chat}


def direct_scores(tr_idx, te_idx):
    p = LogisticRegression(C=1.0, max_iter=3000).fit(onehot[tr_idx], wrong[tr_idx]).predict_proba(onehot[te_idx])[:, 1]
    Xc = np.hstack([onehot, lp])
    rid = Ridge(alpha=1.0).fit(Xc[tr_idx], np.log(CEF[tr_idx]))
    smear = np.mean(np.exp(np.log(CEF[tr_idx]) - rid.predict(Xc[tr_idx])))
    chat = np.exp(rid.predict(Xc[te_idx])) * smear
    trw = tr_idx[wrong[tr_idx] == 1]
    r = LogisticRegression(C=1.0, max_iter=3000).fit(onehot[trw], exp_right[trw]).predict_proba(onehot[te_idx])[:, 1]
    return {"D": p * r / chat}


METHODS = {"cascade A: P(wrong)": ("cascade", casc_scores, "A"), "cascade C: cost-aware": ("cascade", casc_scores, "C"),
           "direct dataset-only": ("direct", direct_scores, "D")}


def outcome(mode, e, idx):
    acc = np.where(e, Se[idx], Sc[idx]).mean()
    cost = (Cc[idx] + np.where(e, Ce[idx], 0)).sum() if mode == "cascade" else np.where(e, Ce[idx], Cc[idx]).sum()
    return acc, cost


store = {}     # (method, tol, seed) -> per-query accuracy and cost arrays
for seed in SEEDS:
    fold = np.zeros(n, int)
    for d in names:
        ii = np.where(ds == d)[0]
        for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(ii)):
            fold[ii[te]] = f
    dec = {(m, t): np.zeros(n, int) for m in METHODS for t in TOLS}
    for f in range(5):
        te_idx, tr_idx = np.where(fold == f)[0], np.where(fold != f)[0]
        s_te = {"cascade": casc_scores(tr_idx, te_idx), "direct": direct_scores(tr_idx, te_idx)}
        s_tr = {"cascade": {"A": np.zeros(len(tr_idx)), "C": np.zeros(len(tr_idx))}, "direct": {"D": np.zeros(len(tr_idx))}}
        for itr, ite in KFold(4, shuffle=True, random_state=seed + 100).split(tr_idx):
            sc1, sc2 = casc_scores(tr_idx[itr], tr_idx[ite]), direct_scores(tr_idx[itr], tr_idx[ite])
            for k in "AC":
                s_tr["cascade"][k][ite] = sc1[k]
            s_tr["direct"]["D"][ite] = sc2["D"]
        acc_e_tr = Se[tr_idx].mean()
        for m, (mode, _, key) in METHODS.items():
            st = s_tr[mode][key]
            cand = []
            for t in np.concatenate([[-np.inf], np.unique(np.quantile(st, np.linspace(0, 1, 301))), [np.inf]]):
                acc, cost = outcome(mode, st > t, tr_idx)
                cand.append((acc, cost / len(tr_idx), t))
            cand.append((acc_e_tr, Ce[tr_idx].mean(), None))
            for tol in TOLS:
                best = min([c for c in cand if c[0] >= acc_e_tr - tol], key=lambda c: c[1])
                dec[(m, tol)][te_idx] = 2 if best[2] is None else (s_te[mode][key] > best[2]).astype(int)
    for (m, tol), e in dec.items():
        mode = METHODS[m][0]
        e1 = e == 1
        acc_q = np.where(e >= 1, Se, Sc)
        cost_q = np.where(e == 2, Ce, (Cc + np.where(e1, Ce, 0)) if mode == "cascade" else np.where(e1, Ce, Cc))
        store[(m, tol, seed)] = (acc_q, cost_q)
    print("seed", seed, "done", flush=True)

rng = np.random.default_rng(0)
idxs = [rng.integers(0, n, n) for _ in range(NBOOT)]
tot = Ce


def stats(acc_q, cost_q, ix):
    return (Se[ix].mean() - acc_q[ix].mean()) * 100, 1 - cost_q[ix].sum() / tot[ix].sum()


L = [f"# X12: intervals for the headline routers (Qwen3-8B -> gpt-5, {n} queries); run {time.strftime('%Y-%m-%d %H:%M')}\n",
     "Honest protocol, fold-seeds 0-2. Intervals = 95% query-level bootstrap (2,000 resamples) on the seed-0 held-out decisions; 'mean of seeds' = mean point estimate over the three fold-seeds.\n",
     "| router | tol (pts) | accuracy loss (pts) seed 0 [95% CI] | saving seed 0 [95% CI] | saving mean of seeds |", "|---|---|---|---|---|"]
for m in METHODS:
    for tol in TOLS:
        ac, co = store[(m, tol, 0)]
        boots = np.array([stats(ac, co, ix) for ix in idxs])
        pt = stats(ac, co, np.arange(n))
        ms = np.mean([stats(*store[(m, tol, s)], np.arange(n))[1] for s in SEEDS])
        L.append(f"| {m} | {tol * 100:.0f} | {pt[0]:+.2f} [{np.percentile(boots[:, 0], 2.5):+.2f}, {np.percentile(boots[:, 0], 97.5):+.2f}] | {pt[1]:+.1%} [{np.percentile(boots[:, 1], 2.5):+.1%}, {np.percentile(boots[:, 1], 97.5):+.1%}] | {ms:+.1%} |")
L += ["\n## Paired differences in saving (seed 0, same bootstrap resamples)\n", "| comparison | tol (pts) | difference [95% CI] | interval excludes 0? |", "|---|---|---|---|"]
for a_, b_ in (("cascade C: cost-aware", "direct dataset-only"), ("cascade C: cost-aware", "cascade A: P(wrong)")):
    for tol in TOLS:
        sa, sb = store[(a_, tol, 0)], store[(b_, tol, 0)]
        d = np.array([stats(*sa, ix)[1] - stats(*sb, ix)[1] for ix in idxs])
        pt = stats(*sa, np.arange(n))[1] - stats(*sb, np.arange(n))[1]
        lo, hi = np.percentile(d, [2.5, 97.5])
        L.append(f"| {a_} minus {b_} | {tol * 100:.0f} | {pt:+.1%} [{lo:+.1%}, {hi:+.1%}] | {'yes' if lo > 0 or hi < 0 else 'no'} |")
L.append(f"\nelapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
