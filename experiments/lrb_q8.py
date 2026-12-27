"""Q8: honest tolerance protocol with cost-aware escalation rankings (gpt-5 pair). CPU only. See CARDS.md card Q8.

Usage: python experiments/lrb_q8.py --feat runs/lrb/logprob_qwen3-8b_20261024_154017.jsonl --out runs/lrb/q8_<TS>.md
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

SEEDS, TOLS = [0, 1, 2, 3, 4], [0.01, 0.02, 0.05]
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


def zmat(cols, tr_idx):
    Z = np.zeros((n, cols.shape[1]))
    trm = np.zeros(n, bool)
    trm[tr_idx] = True
    for d in names:
        m = ds == d
        mu, sd = cols[trm & m].mean(0), cols[trm & m].std(0) + 1e-9
        Z[m] = np.clip((cols[m] - mu) / sd, -5, 5)
    return Z


def scores_for(tr_idx, te_idx):
    X = np.hstack([onehot, zmat(length, tr_idx), zmat(F, tr_idx)])
    p = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr_idx], wrong[tr_idx]).predict_proba(X[te_idx])[:, 1]
    Xc = np.hstack([onehot, zmat(length, tr_idx)])
    rid = Ridge(alpha=1.0).fit(Xc[tr_idx], np.log(CEF[tr_idx]))
    smear = np.mean(np.exp(np.log(CEF[tr_idx]) - rid.predict(Xc[tr_idx])))
    chat = np.exp(rid.predict(Xc[te_idx])) * smear
    trw = tr_idx[wrong[tr_idx] == 1]
    r = LogisticRegression(C=1.0, max_iter=3000).fit(X[trw], exp_right[trw]).predict_proba(X[te_idx])[:, 1]
    return {"A: P(wrong)": p, "B: P(wrong) / cost": p / chat, "C: P(wrong) x P(gpt-5 right) / cost": p * r / chat}


rankings = ["A: P(wrong)", "B: P(wrong) / cost", "C: P(wrong) x P(gpt-5 right) / cost"]
cell = {(k, t): {"short": [], "save": []} for k in rankings + ["random"] for t in TOLS}
for seed in SEEDS:
    fold = np.zeros(n, int)
    for d in names:
        ii = np.where(ds == d)[0]
        for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(ii)):
            fold[ii[te]] = f
    esc = {(k, t): np.zeros(n, int) for k in rankings for t in TOLS}
    for f in range(5):
        te_idx, tr_idx = np.where(fold == f)[0], np.where(fold != f)[0]
        s_te = scores_for(tr_idx, te_idx)
        s_tr = {k: np.zeros(len(tr_idx)) for k in rankings}
        for itr, ite in KFold(4, shuffle=True, random_state=seed + 100).split(tr_idx):
            sc = scores_for(tr_idx[itr], tr_idx[ite])
            for k in rankings:
                s_tr[k][ite] = sc[k]
        acc_e_tr = Se[tr_idx].mean()
        for k in rankings:
            cand = []
            for t in np.concatenate([[-np.inf], np.unique(np.quantile(s_tr[k], np.linspace(0, 1, 301))), [np.inf]]):
                e = s_tr[k] > t
                cand.append((np.where(e, Se[tr_idx], Sc[tr_idx]).mean(), (Cc[tr_idx] + np.where(e, Ce[tr_idx], 0)).mean(), t))
            cand.append((acc_e_tr, Ce[tr_idx].mean(), None))
            for tol in TOLS:
                best = min([c for c in cand if c[0] >= acc_e_tr - tol], key=lambda c: c[1])
                esc[(k, tol)][te_idx] = 2 if best[2] is None else (s_te[k] > best[2]).astype(int)
    for (k, tol), e in esc.items():
        acc = np.where(e >= 1, Se, Sc).mean()
        cost = np.where(e == 2, Ce, Cc + np.where(e == 1, Ce, 0)).sum()
        cell[(k, tol)]["short"].append((Se.mean() - acc) * 100)
        cell[(k, tol)]["save"].append(1 - cost / Ce.sum())
    for tol in TOLS:                                   # random escalation calibrated on the same tolerance (analytic, in-sample)
        q = max(0.0, (Se.mean() - tol - Sc.mean()) / (Se.mean() - Sc.mean()))
        cell[("random", tol)]["short"].append(tol * 100 if q > 0 else (Se.mean() - Sc.mean()) * 100)
        cell[("random", tol)]["save"].append(1 - (Cc.sum() + q * Ce.sum()) / Ce.sum())
    print("seed", seed, "done", flush=True)

L = [f"# Q8: honest tolerance protocol with cost-aware rankings (Qwen3-8B -> gpt-5, {n} queries, 5 fold-seeds); run {time.strftime('%Y-%m-%d %H:%M')}\n",
     f"Always gpt-5 accuracy {Se.mean():.4f}, always cheap {Sc.mean():.4f}. Shortfall = accuracy lost vs always gpt-5 (points). Saving = 1 - realised cost / always-gpt-5 cost. Random escalation is analytic (not cross-fitted).\n",
     "| ranking | tol (pts) | realised shortfall (pts) | realised saving mean +- sd |", "|---|---|---|---|"]
for k in rankings + ["random"]:
    for tol in TOLS:
        sh, sv = np.array(cell[(k, tol)]["short"]), np.array(cell[(k, tol)]["save"])
        L.append(f"| {k} | {tol * 100:.0f} | {sh.mean():+.2f} | {sv.mean():+.1%} +- {sv.std():.1%} |")
L.append(f"\nelapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
