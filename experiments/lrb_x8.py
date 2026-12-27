"""X8: ablation of the pre-answer cost-aware router (dataset only / dataset + prompt length / full). Built from lrb_x7.py. See CARDS.md card X8.

Usage: python experiments/lrb_x7.py --feat runs/lrb/logprob_qwen3-8b_20261024_154017.jsonl --emb runs/lrb/emb_qwen3_0.6b_20261024_142750 --out runs/lrb/x7_<TS>.md
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold

import lrb_honest2 as H

SEEDS, TOLS = [0, 1, 2, 3, 4], [0.01, 0.02, 0.05]
BUDGETS = [0.10, 0.20, 0.35, 0.50, 0.75, 1.00]
ap = argparse.ArgumentParser()
ap.add_argument("--feat", required=True)
ap.add_argument("--emb", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--variant", choices=["dataset", "dataset+length", "full"], required=True)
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
lp = np.log1p(Pc)[:, None]
E_all = np.load(a.emb + ".npy").astype(np.float32)
erow = {tuple(json.loads(l)): i for i, l in enumerate(open(a.emb + ".keys.jsonl", encoding="utf8"))}
E = E_all[[erow[k] for k in keys]]


def design(tr_idx):
    pca = PCA(n_components=32, random_state=0).fit(E[tr_idx])
    Z = pca.transform(E)
    Z = (Z - Z[tr_idx].mean(0)) / (Z[tr_idx].std(0) + 1e-9)
    trm = np.zeros(n, bool)
    trm[tr_idx] = True
    L2 = np.zeros_like(lp)
    for d in names:
        m = ds == d
        L2[m] = (lp[m] - lp[trm & m].mean()) / (lp[trm & m].std() + 1e-9)
    if a.variant == 'dataset':
        return onehot
    if a.variant == 'dataset+length':
        return np.hstack([onehot, L2])
    return np.hstack([onehot, L2, Z])


def scores_for(tr_idx, te_idx):
    X = design(tr_idx)
    p = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr_idx], wrong[tr_idx]).predict_proba(X[te_idx])[:, 1]
    Xc = np.hstack([onehot, lp])
    rid = Ridge(alpha=1.0).fit(Xc[tr_idx], np.log(CEF[tr_idx]))
    smear = np.mean(np.exp(np.log(CEF[tr_idx]) - rid.predict(Xc[tr_idx])))
    chat = np.exp(rid.predict(Xc[te_idx])) * smear
    trw = tr_idx[wrong[tr_idx] == 1]
    r = LogisticRegression(C=1.0, max_iter=3000).fit(X[trw], exp_right[trw]).predict_proba(X[te_idx])[:, 1]
    return p * r / chat


def outcome(e, idx):
    """direct routing: e True = gpt-5 only (cheap not paid), False = cheap only."""
    return np.where(e, Se[idx], Sc[idx]).mean(), np.where(e, Ce[idx], Cc[idx]).sum()


cell = {t: {"short": [], "save": []} for t in TOLS}
curves = []
tot = Ce.sum()
for seed in SEEDS:
    fold = np.zeros(n, int)
    for d in names:
        ii = np.where(ds == d)[0]
        for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(ii)):
            fold[ii[te]] = f
    dec = {t: np.zeros(n, bool) for t in TOLS}
    oof = np.zeros(n)
    for f in range(5):
        te_idx, tr_idx = np.where(fold == f)[0], np.where(fold != f)[0]
        s_te = scores_for(tr_idx, te_idx)
        oof[te_idx] = s_te
        s_tr = np.zeros(len(tr_idx))
        for itr, ite in KFold(4, shuffle=True, random_state=seed + 100).split(tr_idx):
            s_tr[ite] = scores_for(tr_idx[itr], tr_idx[ite])
        acc_e_tr = Se[tr_idx].mean()
        cand = []
        for t in np.concatenate([[-np.inf], np.unique(np.quantile(s_tr, np.linspace(0, 1, 301))), [np.inf]]):
            acc, cost = outcome(s_tr > t, tr_idx)
            cand.append((acc, cost, t))
        for tol in TOLS:
            best = min([c for c in cand if c[0] >= acc_e_tr - tol], key=lambda c: c[1])
            dec[tol][te_idx] = s_te > best[2]
    for tol in TOLS:
        acc, cost = outcome(dec[tol], np.arange(n))
        cell[tol]["short"].append((Se.mean() - acc) * 100)
        cell[tol]["save"].append(1 - cost / tot)
    taus = np.concatenate([[-np.inf], np.unique(np.quantile(oof, np.linspace(0, 1, 401))), [np.inf]])
    pts = np.array([[outcome(oof > t, np.arange(n))[1] / tot, outcome(oof > t, np.arange(n))[0]] for t in taus])
    curves.append(pts)
    print("seed", seed, "done", flush=True)


def acc_at(pts, b):
    ok = pts[:, 0] <= b + 1e-12
    return pts[ok, 1].max() if ok.any() else np.nan


L = [f"# X8 variant {a.variant}: pre-answer cost-aware routing (query features only), {n} queries, 5 fold-seeds; run {time.strftime('%Y-%m-%d %H:%M')}\n",
     f"Always gpt-5 accuracy {Se.mean():.4f}, always cheap {Sc.mean():.4f}. Honest protocol (training-chosen thresholds). Cost counts only the chosen model.\n",
     "| tol (pts) | realised accuracy loss (pts) | realised saving mean +- sd | cascade C (Q8) for comparison |", "|---|---|---|---|"]
q8 = {0.01: "16.8%", 0.02: "25.6%", 0.05: "47.8%"}
for tol in TOLS:
    sh, sv = np.array(cell[tol]["short"]), np.array(cell[tol]["save"])
    L.append(f"| {tol * 100:.0f} | {sh.mean():+.2f} | {sv.mean():+.1%} +- {sv.std():.1%} | {q8[tol]} |")
L += ["\nAccuracy at a cost budget (relative to always-gpt-5), mean over seeds:\n", "| " + " | ".join(f"{b:.0%}" for b in BUDGETS) + " |", "|" + "---|" * len(BUDGETS),
      "| " + " | ".join(f"{np.nanmean([acc_at(c, b) for c in curves]):.3f}" for b in BUDGETS) + " |",
      "\n(Q7 cascade ranking C: 10% 0.728, 20% 0.751, 35% 0.779, 50% 0.805, 75% 0.841, 100% 0.857; random escalation 0.692, 0.709, 0.736, 0.763, 0.807, 0.851.)",
      f"\nelapsed {time.time() - t0:.0f}s"]
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
