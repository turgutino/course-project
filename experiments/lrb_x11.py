"""X11: safety margin for few-shot threshold recalibration (gpt-5 pair). Built from lrb_q10.py. See CARDS.md card X11.

Usage: python experiments/lrb_q10.py --feat runs/lrb/logprob_qwen3-8b_20261024_154017.jsonl --out runs/lrb/q10_<TS>.md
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

TOLS, KS, DRAWS = [0.05, 0.045, 0.04, 0.035, 0.03], [25, 50, 100], 30   # internal tolerance = 5 points minus a safety margin of 0 / 0.5 / 1 / 1.5 / 2 points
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
COLS = np.hstack([length, F])


def zall(ref_by_ds):
    Z = np.zeros((n, COLS.shape[1]))
    for d in names:
        m = ds == d
        ref = ref_by_ds[d]
        mu, sd = COLS[ref].mean(0), COLS[ref].std(0) + 1e-9
        Z[m] = np.clip((COLS[m] - mu) / sd, -5, 5)
    return Z


def scores_for(tr_idx, te_idx):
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
    return {"A": p, "C": p * r / chat}


def choose(score, idx, tol):
    """cheapest threshold on queries idx whose accuracy reaches always-gpt-5 accuracy minus tol; None = call gpt-5 only."""
    acc_e = Se[idx].mean()
    cand = []
    for t in np.concatenate([[-np.inf], np.unique(score), [np.inf]]):
        e = score > t
        cand.append((np.where(e, Se[idx], Sc[idx]).mean(), (Cc[idx] + np.where(e, Ce[idx], 0)).mean(), t))
    cand.append((acc_e, Ce[idx].mean(), None))
    return min([c for c in cand if c[0] >= acc_e - tol], key=lambda c: c[1])[2]


def realise(score, idx, thr):
    if thr is None:
        return (Se[idx].mean() - Se[idx].mean()) * 100, 0.0
    e = score > thr
    acc = np.where(e, Se[idx], Sc[idx]).mean()
    cost = (Cc[idx] + np.where(e, Ce[idx], 0)).sum()
    return (Se[idx].mean() - acc) * 100, 1 - cost / Ce[idx].sum()


rng = np.random.default_rng(0)
out = {}   # (dataset, ranking, tol, k) -> list of (loss, save) over draws
for held in names:
    te_all = np.where(ds == held)[0]
    tr = np.where(ds != held)[0]
    s_te = scores_for(tr, te_all)
    s_tr = {"A": np.zeros(len(tr)), "C": np.zeros(len(tr))}
    for itr, ite in KFold(4, shuffle=True, random_state=0).split(tr):
        sc = scores_for(tr[itr], tr[ite])
        for k in s_tr:
            s_tr[k][ite] = sc[k]
    for rk in ("A", "C"):
        for tol in TOLS:
            thr0 = choose(s_tr[rk], tr, tol)
            out.setdefault((held, rk, tol, 0), []).append(realise(s_te[rk], np.arange(len(te_all)) * 0 + te_all, thr0) if thr0 is not None else (0.0, 0.0))
            for k in KS:
                if k > len(te_all) // 2:
                    continue
                for _ in range(DRAWS):
                    perm = rng.permutation(len(te_all))
                    lab, rest = perm[:k], perm[k:]
                    thr = choose(s_te[rk][lab], te_all[lab], tol)
                    sc_rest = s_te[rk][rest]
                    idx_rest = te_all[rest]
                    if thr is None:
                        out.setdefault((held, rk, tol, k), []).append((0.0, 0.0))
                    else:
                        e = sc_rest > thr
                        acc = np.where(e, Se[idx_rest], Sc[idx_rest]).mean()
                        cost = (Cc[idx_rest] + np.where(e, Ce[idx_rest], 0)).sum()
                        out.setdefault((held, rk, tol, k), []).append(((Se[idx_rest].mean() - acc) * 100, 1 - cost / Ce[idx_rest].sum()))
    print(held, "done", flush=True)

L = [f"# Q10: few-shot recalibration on a new dataset (gpt-5 pair, held-out dataset, {DRAWS} random draws); run {time.strftime('%Y-%m-%d %H:%M')}\n",
     "Cell = realised accuracy loss (points) / cost saving on the remaining queries of the held-out dataset. k = 0 is the threshold transferred from the other four datasets (Q9). Pooled = query-weighted mean over datasets where that k was possible.\n"]
for tol in TOLS:
    for rk in ("A", "C"):
        L += [f"\n## ranking {rk}, tolerance {tol * 100:.1f} points internal (the accuracy target stays 5.0 points; margin = {5.0 - tol * 100:.1f})\n", "| held-out dataset | n | k=0 (transferred) | k=10 | k=25 | k=50 | k=100 |", "|---|---|---|---|---|---|---|"]
        pooled = {k: [0, 0.0, 0.0] for k in [0] + KS}
        for held in names:
            nn = int((ds == held).sum())
            cells = []
            for k in [0] + KS:
                v = out.get((held, rk, tol, k))
                if not v:
                    cells.append("n/a")
                    continue
                v = np.array(v)
                cells.append(f"{v[:, 0].mean():+.2f} / {v[:, 1].mean():+.1%}")
                pooled[k][0] += nn
                pooled[k][1] += nn * v[:, 0].mean()
                pooled[k][2] += nn * v[:, 1].mean()
            L.append(f"| {held} | {nn} | " + " | ".join(cells) + " |")
        L.append("| POOLED (weighted) | | " + " | ".join(f"{p[1] / p[0]:+.2f} / {p[2] / p[0]:+.1%}" if p[0] else "n/a" for p in pooled.values()) + " |")
L.append(f"\nelapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
