"""X13 step 2: hidden-state probes versus token-probability features (gpt-5 pair). CPU only. See CARDS.md card X13.

Usage: python experiments/lrb_x13.py --feat runs/lrb/logprob_qwen3-8b_20261024_154017.jsonl --hidden runs/lrb/hidden_qwen3-8b_<TS> --out runs/lrb/x13_<TS>.md
"""
import argparse
import glob
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

import lrb_honest2 as H

SEEDS, TOLS, NBOOT = [0, 1, 2], [0.01, 0.02, 0.05], 2000
ap = argparse.ArgumentParser()
ap.add_argument("--feat", required=True)
ap.add_argument("--hidden", required=True)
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

pos = {f"{k[0]}|{k[1]}|{k[2]}": i for i, k in enumerate(keys)}
blocks, have = {}, np.zeros(n, bool)
for part in sorted(glob.glob(os.path.join(a.hidden + "_parts", "part_*.npz"))):
    z = np.load(part, allow_pickle=False)
    for j, rec in enumerate(z["rec"].tolist()):
        if rec in pos:
            i = pos[rec]
            have[i] = True
            for k in z.files:
                if k != "rec":
                    blocks.setdefault(k, np.zeros((n, z[k].shape[1]), np.float16))[i] = z[k][j]
print("queries with hidden features:", int(have.sum()), "of", n, "blocks:", sorted(blocks), flush=True)
if not have.all():
    sys.exit("some queries lack hidden features; run lrb_hidden.py to completion first")
blocks = {k: v.astype(np.float32) for k, v in blocks.items()}


def zmat(cols, tr_idx):
    Z = np.zeros((n, cols.shape[1]))
    trm = np.zeros(n, bool)
    trm[tr_idx] = True
    for d in names:
        m = ds == d
        mu, sd = cols[trm & m].mean(0), cols[trm & m].std(0) + 1e-9
        Z[m] = np.clip((cols[m] - mu) / sd, -5, 5)
    return Z


def v5(tr_idx):
    return np.hstack([onehot, zmat(length, tr_idx), zmat(F, tr_idx)])


def pca_block(name, k):
    def fn(tr_idx):
        Zb = zmat(blocks[name], tr_idx)
        pca = PCA(n_components=k, random_state=0).fit(Zb[tr_idx])
        Z = pca.transform(Zb)
        return (Z - Z[tr_idx].mean(0)) / (Z[tr_idx].std(0) + 1e-9)
    return fn


def folds_for(seed):
    fold = np.zeros(n, int)
    for d in names:
        ii = np.where(ds == d)[0]
        for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(ii)):
            fold[ii[te]] = f
    return fold


def oof_auc(design, C):
    out = []
    for seed in SEEDS:
        fold, p = folds_for(seed), np.zeros(n)
        for f in range(5):
            te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
            X = design(tr)
            p[te] = LogisticRegression(C=C, max_iter=3000).fit(X[tr], wrong[tr]).predict_proba(X[te])[:, 1]
        out.append((roc_auc_score(wrong, p), ((p - wrong) ** 2).mean()))
    return np.mean(out, 0)


L = [f"# X13: hidden-state probes vs token probabilities (Qwen3-8B -> gpt-5, {n} queries); run {time.strftime('%Y-%m-%d %H:%M')}\n",
     "Held-out AUROC / Brier of P(cheap wrong), mean over 3 fold-seeds. Probe = logistic regression (C = 0.1) on a PCA (fitted on training folds) of the z-scored hidden state. Reference: V5 (dataset + length + token-probability features).\n",
     "| signal | PCA dims | AUROC | Brier |", "|---|---|---|---|"]
auc_v5 = oof_auc(v5, 1.0)
L.append(f"| V5 token-probability features (reference) | - | {auc_v5[0]:.3f} | {auc_v5[1]:.3f} |")
best = (0, None, None)
for name in sorted(blocks):
    for k in (32, 64):
        r = oof_auc(pca_block(name, k), 0.1)
        L.append(f"| hidden {name} | {k} | {r[0]:.3f} | {r[1]:.3f} |")
        if r[0] > best[0]:
            best = (r[0], name, k)
        print(name, k, f"{r[0]:.3f}", flush=True)
bname, bk = best[1], best[2]
design_probe = pca_block(bname, bk)
design_v5probe = lambda tr: np.hstack([v5(tr), pca_block(bname, bk)(tr)])
r_vp = oof_auc(design_v5probe, 0.3)
L.append(f"| V5 + best probe ({bname}, {bk}) | {bk} | {r_vp[0]:.3f} | {r_vp[1]:.3f} |")
L.append(f"\nBest probe block: {bname} with {bk} components (AUROC {best[0]:.3f}).\n")

# honest saving with ranking C using each P(wrong) design (r and cost model as in X12)
def scores(design_p, tr_idx, te_idx):
    X = design_p(tr_idx)
    p = LogisticRegression(C=0.3, max_iter=3000).fit(X[tr_idx], wrong[tr_idx]).predict_proba(X[te_idx])[:, 1]
    Xv = v5(tr_idx)
    Xc = np.hstack([onehot, zmat(length, tr_idx)])
    rid = Ridge(alpha=1.0).fit(Xc[tr_idx], np.log(CEF[tr_idx]))
    smear = np.mean(np.exp(np.log(CEF[tr_idx]) - rid.predict(Xc[tr_idx])))
    chat = np.exp(rid.predict(Xc[te_idx])) * smear
    trw = tr_idx[wrong[tr_idx] == 1]
    r = LogisticRegression(C=1.0, max_iter=3000).fit(Xv[trw], exp_right[trw]).predict_proba(Xv[te_idx])[:, 1]
    return p * r / chat


designs = {"V5 (token probabilities)": v5, f"probe {bname} {bk}": design_probe, "V5 + probe": design_v5probe}
store = {}
for seed in SEEDS:
    fold = folds_for(seed)
    dec = {(m, t): np.zeros(n, int) for m in designs for t in TOLS}
    for f in range(5):
        te_idx, tr_idx = np.where(fold == f)[0], np.where(fold != f)[0]
        for m, dp in designs.items():
            s_te = scores(dp, tr_idx, te_idx)
            s_tr = np.zeros(len(tr_idx))
            for itr, ite in KFold(4, shuffle=True, random_state=seed + 100).split(tr_idx):
                s_tr[ite] = scores(dp, tr_idx[itr], tr_idx[ite])
            acc_e_tr = Se[tr_idx].mean()
            cand = []
            for t in np.concatenate([[-np.inf], np.unique(np.quantile(s_tr, np.linspace(0, 1, 301))), [np.inf]]):
                e = s_tr > t
                cand.append((np.where(e, Se[tr_idx], Sc[tr_idx]).mean(), (Cc[tr_idx] + np.where(e, Ce[tr_idx], 0)).mean(), t))
            cand.append((acc_e_tr, Ce[tr_idx].mean(), None))
            for tol in TOLS:
                bst = min([c for c in cand if c[0] >= acc_e_tr - tol], key=lambda c: c[1])
                dec[(m, tol)][te_idx] = 2 if bst[2] is None else (s_te > bst[2]).astype(int)
    for (m, tol), e in dec.items():
        acc_q = np.where(e >= 1, Se, Sc)
        cost_q = np.where(e == 2, Ce, Cc + np.where(e == 1, Ce, 0))
        store[(m, tol, seed)] = (acc_q, cost_q)
    print("honest seed", seed, "done", flush=True)

rng = np.random.default_rng(0)
idxs = [rng.integers(0, n, n) for _ in range(NBOOT)]
L += ["## Honest saving with ranking C (training-chosen thresholds), mean over 3 fold-seeds; seed-0 realised loss in brackets\n",
      "| P(wrong) signal | 1 pt | 2 pts | 5 pts |", "|---|---|---|---|"]
for m in designs:
    cells = []
    for tol in TOLS:
        sv = [1 - store[(m, tol, s)][1].sum() / Ce.sum() for s in SEEDS]
        ls = (Se.mean() - store[(m, tol, 0)][0].mean()) * 100
        cells.append(f"{np.mean(sv):+.1%} ({ls:+.2f})")
    L.append(f"| {m} | " + " | ".join(cells) + " |")
L += ["\nPaired difference in saving against V5 (seed 0, bootstrap 95% interval):\n", "| comparison | tol | difference [95% CI] |", "|---|---|---|"]
for m in list(designs)[1:]:
    for tol in TOLS:
        a1, c1 = store[(m, tol, 0)]
        a0, c0 = store[("V5 (token probabilities)", tol, 0)]
        d = np.array([(1 - c1[ix].sum() / Ce[ix].sum()) - (1 - c0[ix].sum() / Ce[ix].sum()) for ix in idxs])
        pt = (1 - c1.sum() / Ce.sum()) - (1 - c0.sum() / Ce.sum())
        lo, hi = np.percentile(d, [2.5, 97.5])
        L.append(f"| {m} minus V5 | {tol * 100:.0f} | {pt:+.1%} [{lo:+.1%}, {hi:+.1%}] |")
L.append(f"\nelapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
