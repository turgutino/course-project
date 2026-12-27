"""Q9: leave-one-dataset-out generalisation of the cost-aware cascade (gpt-5 pair). CPU only. See CARDS.md card Q9.

Usage: python experiments/lrb_q9.py --feat runs/lrb/logprob_qwen3-8b_20261024_154017.jsonl --out runs/lrb/q9_<TS>.md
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

SEEDS, TOLS = [0, 1, 2, 3, 4], [0.02, 0.05]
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
length = np.stack([np.log1p(Tc), np.log1p(Pc)], 1)
raw_cost_feats = length.copy()
COLS = np.hstack([length, F])


def zall(ref_by_ds):
    """z-score every dataset with the label-free statistics of its own queries (training datasets: their training queries)."""
    Z = np.zeros((n, COLS.shape[1]))
    for d in names:
        m = ds == d
        ref = ref_by_ds[d]
        mu, sd = COLS[ref].mean(0), COLS[ref].std(0) + 1e-9
        Z[m] = np.clip((COLS[m] - mu) / sd, -5, 5)
    return Z


def scores_for(tr_idx, te_idx):
    """tr_idx: training queries (other datasets); te_idx: queries to score."""
    ref = {}
    for d in names:
        m = np.where(ds == d)[0]
        inter = np.intersect1d(m, tr_idx)
        ref[d] = inter if len(inter) > 5 else m
    X = zall(ref)
    p = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr_idx], wrong[tr_idx]).predict_proba(X[te_idx])[:, 1]
    rid = Ridge(alpha=1.0).fit(raw_cost_feats[tr_idx], np.log(CEF[tr_idx]))
    smear = np.mean(np.exp(np.log(CEF[tr_idx]) - rid.predict(raw_cost_feats[tr_idx])))
    chat = np.exp(rid.predict(raw_cost_feats[te_idx])) * smear
    trw = tr_idx[wrong[tr_idx] == 1]
    r = LogisticRegression(C=1.0, max_iter=3000).fit(X[trw], exp_right[trw]).predict_proba(X[te_idx])[:, 1]
    return {"A": p, "B": p / chat, "C": p * r / chat}


res = {(d, k, t): [] for d in names + ["POOLED"] for k in "ABC" for t in TOLS}
for seed in SEEDS:
    pooled = {(k, t): np.zeros(n, int) for k in "ABC" for t in TOLS}
    for held in names:
        te = np.where(ds == held)[0]
        tr = np.where(ds != held)[0]
        s_te = scores_for(tr, te)
        s_tr = {k: np.zeros(len(tr)) for k in "ABC"}
        for itr, ite in KFold(4, shuffle=True, random_state=seed).split(tr):
            sc = scores_for(tr[itr], tr[ite])
            for k in "ABC":
                s_tr[k][ite] = sc[k]
        acc_e_tr = Se[tr].mean()
        for k in "ABC":
            cand = []
            for t in np.concatenate([[-np.inf], np.unique(np.quantile(s_tr[k], np.linspace(0, 1, 301))), [np.inf]]):
                e = s_tr[k] > t
                cand.append((np.where(e, Se[tr], Sc[tr]).mean(), (Cc[tr] + np.where(e, Ce[tr], 0)).mean(), t))
            cand.append((acc_e_tr, Ce[tr].mean(), None))
            for tol in TOLS:
                best = min([c for c in cand if c[0] >= acc_e_tr - tol], key=lambda c: c[1])
                dec = np.full(len(te), 2) if best[2] is None else (s_te[k] > best[2]).astype(int)
                pooled[(k, tol)][te] = dec
                acc = np.where(dec >= 1, Se[te], Sc[te]).mean()
                cost = np.where(dec == 2, Ce[te], Cc[te] + np.where(dec == 1, Ce[te], 0)).sum()
                res[(held, k, tol)].append(((Se[te].mean() - acc) * 100, 1 - cost / Ce[te].sum()))
    for (k, tol), dec in pooled.items():
        acc = np.where(dec >= 1, Se, Sc).mean()
        cost = np.where(dec == 2, Ce, Cc + np.where(dec == 1, Ce, 0)).sum()
        res[("POOLED", k, tol)].append(((Se.mean() - acc) * 100, 1 - cost / Ce.sum()))
    print("seed", seed, "done", flush=True)

L = [f"# Q9: leave-one-dataset-out (Qwen3-8B -> gpt-5, {n} queries); run {time.strftime('%Y-%m-%d %H:%M')}\n",
     "Trained on four datasets, evaluated on the fifth; thresholds chosen on the training datasets only. Cell = realised accuracy loss (points) / realised cost saving, mean over 5 inner seeds. Random = analytic (calibrated to the tolerance on the evaluated set itself, so it is a favourable reference for random).\n",
     "| held-out dataset | n | always-gpt-5 acc | always-cheap acc | ranking | tol 2 pts | tol 5 pts | random 2 / 5 |", "|---|---|---|---|---|---|---|---|"]
for d in names + ["POOLED"]:
    m = np.ones(n, bool) if d == "POOLED" else ds == d
    rnd = []
    for tol in TOLS:
        q = max(0.0, (Se[m].mean() - tol - Sc[m].mean()) / max(1e-9, Se[m].mean() - Sc[m].mean()))
        q = min(q, 1.0)
        rnd.append(1 - (Cc[m].sum() + q * Ce[m].sum()) / Ce[m].sum())
    for k in "ABC":
        cells = []
        for tol in TOLS:
            v = np.array(res[(d, k, tol)])
            cells.append(f"{v[:, 0].mean():+.2f} / {v[:, 1].mean():+.1%}")
        L.append(f"| {d} | {m.sum()} | {Se[m].mean():.3f} | {Sc[m].mean():.3f} | {k} | {cells[0]} | {cells[1]} | {rnd[0]:+.1%} / {rnd[1]:+.1%} |")
L.append(f"\nelapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
