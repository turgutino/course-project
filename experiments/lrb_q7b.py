"""Q7: cost-aware escalation ranking (gpt-5 pair). CPU only. See experiments/CARDS.md, card Q7.

Usage: python experiments/lrb_q7.py --feat runs/lrb/logprob_qwen3-8b_20261024_154017.jsonl --out runs/lrb/q7_<TS>.md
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

SEEDS = [0, 1, 2]
BUDGETS = [0.10, 0.20, 0.35, 0.50, 0.75, 1.00]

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
ds = np.array([f"{k[0]}/{k[1]}" for k in keys])
names = sorted(set(ds))
wrong = (Sc < 0.5).astype(int)
exp_right = (Se >= 0.5).astype(int)
onehot = np.stack([(ds == d).astype(float) for d in names], 1)
length = np.stack([np.log1p(Tc), np.log1p(Pc)], 1)
tot = Ce.sum()
CEF = np.maximum(Ce, 1e-4)      # a few gpt-5 records have cost 0 (failed calls, zero tokens): floor for the log-cost model only


def zmat(cols, tr_idx):
    Z = np.zeros((n, cols.shape[1]))
    trm = np.zeros(n, bool)
    trm[tr_idx] = True
    for d in names:
        m = ds == d
        mu, sd = cols[trm & m].mean(0), cols[trm & m].std(0) + 1e-9
        Z[m] = np.clip((cols[m] - mu) / sd, -5, 5)
    return Z


def v5(tr):
    return np.hstack([onehot, zmat(length, tr), zmat(F, tr)])


def curve(score):
    taus = np.concatenate([[-np.inf], np.unique(np.quantile(score, np.linspace(0, 1, 401))), [np.inf]])
    pts = []
    for t in taus:
        e = score > t
        pts.append(((Cc.sum() + np.where(e, Ce, 0).sum()) / tot, np.where(e, Se, Sc).mean()))
    return np.array(pts)


def acc_at(pts, b):
    ok = pts[:, 0] <= b + 1e-12
    return pts[ok, 1].max() if ok.any() else np.nan


def mean_acc(pts):
    grid = np.linspace(0.1, 1.0, 19)
    return np.mean([acc_at(pts, b) for b in grid])


res = {k: [] for k in ("A: P(wrong)", "B: P(wrong) / cost", "C: P(wrong) x P(gpt-5 right) / cost", "D: P(wrong) x P(gpt-5 right)", "random", "bound")}
cost_r2 = []
for seed in SEEDS:
    fold = np.zeros(n, int)
    for d in names:
        ii = np.where(ds == d)[0]
        for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(ii)):
            fold[ii[te]] = f
    p, chat, r = np.zeros(n), np.zeros(n), np.zeros(n)
    for f in range(5):
        te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
        X = v5(tr)
        p[te] = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr], wrong[tr]).predict_proba(X[te])[:, 1]
        Xc = np.hstack([onehot, zmat(length, tr)])
        rid = Ridge(alpha=1.0).fit(Xc[tr], np.log(CEF[tr]))
        smear = np.mean(np.exp(np.log(CEF[tr]) - rid.predict(Xc[tr])))
        chat[te] = np.exp(rid.predict(Xc[te])) * smear
        trw = tr[wrong[tr] == 1]
        r[te] = LogisticRegression(C=1.0, max_iter=3000).fit(X[trw], exp_right[trw]).predict_proba(X[te])[:, 1]
    cost_r2.append(1 - ((np.log(CEF) - np.log(chat)) ** 2).sum() / ((np.log(CEF) - np.log(CEF).mean()) ** 2).sum())
    scores = {"A: P(wrong)": p, "B: P(wrong) / cost": p / chat, "C: P(wrong) x P(gpt-5 right) / cost": p * r / chat, "D: P(wrong) x P(gpt-5 right)": p * r}
    for k, s in scores.items():
        res[k].append(curve(s))
    rng = np.random.default_rng(seed)
    res["random"].append(curve(rng.random(n)))
    cand = np.where((Sc < 0.5) & (Se >= 0.5))[0]
    cand = cand[np.argsort(Ce[cand])]
    cc, cg = np.cumsum(Ce[cand]), np.cumsum((Se[cand] - Sc[cand]) / n)
    res["bound"].append(np.array([((Cc.sum() + (cc[k - 1] if k else 0)) / tot, Sc.mean() + (cg[k - 1] if k else 0)) for k in range(len(cand) + 1)]))
    print("seed", seed, "done", flush=True)

L = [f"# Q7: cost-aware escalation ranking (Qwen3-8B -> gpt-5, {n} queries, 3 fold-seeds); run {time.strftime('%Y-%m-%d %H:%M')}\n",
     f"Predicted-cost model (log scale, held-out) R^2 = {np.mean(cost_r2):.2f}. Cell = accuracy at the best operating point whose cost is at most the budget (fraction of always-gpt-5 cost; the cheap model is always paid). Mean over 3 seeds.\n",
     "| ranking | " + " | ".join(f"{b:.0%}" for b in BUDGETS) + " | mean over 10-100% grid |", "|---|" + "---|" * (len(BUDGETS) + 1)]
for k, curves in res.items():
    vals = [np.nanmean([acc_at(c, b) for c in curves]) for b in BUDGETS]
    L.append(f"| {k} | " + " | ".join(f"{v:.3f}" for v in vals) + f" | {np.nanmean([mean_acc(c) for c in curves]):.3f} |")
L.append(f"\nReference points: always cheap {Sc.mean():.3f}, always gpt-5 {Se.mean():.3f}.\nelapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
