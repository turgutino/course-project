"""X9: within-dataset value of the query-level signal (gpt-5 pair). CPU only. See CARDS.md card X9.

Usage: python experiments/lrb_x9.py --feat runs/lrb/logprob_qwen3-8b_20261024_154017.jsonl --out runs/lrb/x9_<TS>.md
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

SEEDS, TOLS, MIN_N = [0, 1, 2, 3, 4], [0.02, 0.05], 150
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
n_all = len(keys)
Sc_all, Cc_all, Pc_all, Tc_all, Se_all, Ce_all = A.T[:6]
ds_all = np.array([f"{k[0]}/{k[1]}" for k in keys])

L = [f"# X9: within-dataset value of the query-level signal (Qwen3-8B -> gpt-5); run {time.strftime('%Y-%m-%d %H:%M')}\n",
     "Each dataset is analysed on its own (5-fold cross-fit inside the dataset, 5 fold-seeds, thresholds chosen on training queries only). Cell = realised accuracy loss (points) / realised cost saving, mean over seeds. Random escalation is analytic (calibrated to the tolerance on the same queries, so favourable to random).\n",
     "| dataset | n | always gpt-5 acc | always cheap acc | tol (pts) | A: P(wrong) | C: cost-aware | random | cheap alone within tol? |", "|---|---|---|---|---|---|---|---|---|"]
for d in sorted(set(ds_all)):
    idx_all = np.where(ds_all == d)[0]
    n = len(idx_all)
    if n < MIN_N:
        continue
    Sc, Cc, Pc, Tc, Se, Ce = Sc_all[idx_all], Cc_all[idx_all], Pc_all[idx_all], Tc_all[idx_all], Se_all[idx_all], Ce_all[idx_all]
    Fd = F[idx_all]
    CEF = np.maximum(Ce, 1e-4)
    wrong = (Sc < 0.5).astype(int)
    exp_right = (Se >= 0.5).astype(int)
    length = np.stack([np.log1p(Tc), np.log1p(Pc)], 1)

    def zmat(cols, tr_idx):
        mu, sd = cols[tr_idx].mean(0), cols[tr_idx].std(0) + 1e-9
        return np.clip((cols - mu) / sd, -5, 5)

    def scores_for(tr_idx, te_idx):
        X = np.hstack([zmat(length, tr_idx), zmat(Fd, tr_idx)])
        p = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr_idx], wrong[tr_idx]).predict_proba(X[te_idx])[:, 1]
        rid = Ridge(alpha=1.0).fit(length[tr_idx], np.log(CEF[tr_idx]))
        smear = np.mean(np.exp(np.log(CEF[tr_idx]) - rid.predict(length[tr_idx])))
        chat = np.exp(rid.predict(length[te_idx])) * smear
        trw = tr_idx[wrong[tr_idx] == 1]
        if len(trw) > 5 and exp_right[trw].min() != exp_right[trw].max():
            r = LogisticRegression(C=1.0, max_iter=3000).fit(X[trw], exp_right[trw]).predict_proba(X[te_idx])[:, 1]
        else:
            r = np.full(len(te_idx), exp_right[trw].mean() if len(trw) else 0.5)
        return {"A": p, "C": p * r / chat}

    res = {(k, t): [] for k in "AC" for t in TOLS}
    for seed in SEEDS:
        dec = {(k, t): np.zeros(n, int) for k in "AC" for t in TOLS}
        for tr_idx, te_idx in KFold(5, shuffle=True, random_state=seed).split(np.arange(n)):
            s_te = scores_for(tr_idx, te_idx)
            s_tr = {k: np.zeros(len(tr_idx)) for k in "AC"}
            for itr, ite in KFold(4, shuffle=True, random_state=seed + 100).split(tr_idx):
                sc = scores_for(tr_idx[itr], tr_idx[ite])
                for k in "AC":
                    s_tr[k][ite] = sc[k]
            acc_e_tr = Se[tr_idx].mean()
            for k in "AC":
                cand = []
                for t in np.concatenate([[-np.inf], np.unique(np.quantile(s_tr[k], np.linspace(0, 1, 201))), [np.inf]]):
                    e = s_tr[k] > t
                    cand.append((np.where(e, Se[tr_idx], Sc[tr_idx]).mean(), (Cc[tr_idx] + np.where(e, Ce[tr_idx], 0)).mean(), t))
                cand.append((acc_e_tr, Ce[tr_idx].mean(), None))
                for tol in TOLS:
                    best = min([c for c in cand if c[0] >= acc_e_tr - tol], key=lambda c: c[1])
                    dec[(k, tol)][te_idx] = 2 if best[2] is None else (s_te[k] > best[2]).astype(int)
        for key, e in dec.items():
            acc = np.where(e >= 1, Se, Sc).mean()
            cost = np.where(e == 2, Ce, Cc + np.where(e == 1, Ce, 0)).sum()
            res[key].append(((Se.mean() - acc) * 100, 1 - cost / Ce.sum()))
    for tol in TOLS:
        q = min(1.0, max(0.0, (Se.mean() - tol - Sc.mean()) / max(1e-9, Se.mean() - Sc.mean())))
        rnd = 1 - (Cc.sum() + q * Ce.sum()) / Ce.sum()
        cheap_ok = "yes" if Sc.mean() >= Se.mean() - tol else "no"
        cells = []
        for k in "AC":
            v = np.array(res[(k, tol)])
            cells.append(f"{v[:, 0].mean():+.2f} / {v[:, 1].mean():+.1%} (sd {v[:, 1].std():.1%})")
        L.append(f"| {d} | {n} | {Se.mean():.3f} | {Sc.mean():.3f} | {tol * 100:.0f} | {cells[0]} | {cells[1]} | {rnd:+.1%} | {cheap_ok} |")
    print(d, "done", flush=True)
L.append(f"\nelapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
