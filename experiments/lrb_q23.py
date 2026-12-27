"""Q2 + Q3: calibration comparison and feature ablations for the own-confidence cascade (gpt-5 pair). CPU only.

See experiments/CARDS.md, card "Q2 + Q3". Reuses load_pair / PROB_FEATS from lrb_honest2.py.
Usage: python experiments/lrb_q23.py --feat runs/lrb/logprob_qwen3-8b_20261024_154017.jsonl --out runs/lrb/q23_<TS>.md
"""
import argparse
import os
import sys
import time
import json

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

import lrb_honest2 as H

SEEDS, TOLS = [0, 1, 2], [0.02, 0.05]
GROUPS = {
    "all 13 features": H.PROB_FEATS,
    "whole-output only": ["mean_lp", "min_lp", "p05_lp", "frac_p_lt_half", "mean_ent", "mean_margin"],
    "last-256-tokens only": ["tail_mean_lp", "tail_min_lp", "tail_p05_lp", "tail_frac_p_lt_half", "tail_mean_ent", "tail_mean_margin"],
    "log-prob features only": ["mean_lp", "min_lp", "p05_lp", "frac_p_lt_half", "tail_mean_lp", "tail_min_lp", "tail_p05_lp", "tail_frac_p_lt_half"],
    "entropy only": ["mean_ent", "tail_mean_ent"],
    "margin only": ["mean_margin", "tail_mean_margin"],
    "truncated flag only": ["truncated"],
    "mean_lp + mean_margin (2 features)": ["mean_lp", "mean_margin"],
}


def ece_w(p, y, nb=10):
    idx = np.minimum((p * nb).astype(int), nb - 1)
    return sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(nb) if (idx == b).any())


def ece_m(p, y, nb=10):
    order = np.argsort(p)
    return sum(abs(y[g].mean() - p[g].mean()) * len(g) / len(p) for g in np.array_split(order, nb))


def main():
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
    onehot = np.stack([(ds == d).astype(float) for d in names], 1)
    length = np.stack([np.log1p(Tc), np.log1p(Pc)], 1)
    col = {c: i for i, c in enumerate(H.PROB_FEATS)}

    def zmat(cols, tr_idx):
        Z = np.zeros((n, cols.shape[1]))
        trm = np.zeros(n, bool)
        trm[tr_idx] = True
        for d in names:
            m = ds == d
            mu, sd = cols[trm & m].mean(0), cols[trm & m].std(0) + 1e-9
            Z[m] = np.clip((cols[m] - mu) / sd, -5, 5)
        return Z

    def make_design(feature_names, with_context):
        sel = [col[c] for c in feature_names]

        def design(tr_idx):
            parts = [zmat(F[:, sel], tr_idx)]
            if with_context:
                parts = [onehot, zmat(length, tr_idx)] + parts
            return np.hstack(parts)
        return design

    def logit_model():
        return LogisticRegression(C=1.0, max_iter=3000)

    def gbm_model():
        return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=3, l2_regularization=1.0, random_state=0)

    def fit_pred(design, mk, tr_idx, te_idx):
        X = design(tr_idx)
        return mk().fit(X[tr_idx], wrong[tr_idx]).predict_proba(X[te_idx])[:, 1]

    def calibrator(kind, p_tr, y_tr):
        if kind == "raw":
            return lambda p: p
        eps = 1e-4
        lg = lambda p: np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
        if kind == "platt":
            m = LogisticRegression(C=1e6, max_iter=1000).fit(lg(p_tr)[:, None], y_tr)
            return lambda p: m.predict_proba(lg(p)[:, None])[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_tr, y_tr)
        return lambda p: iso.predict(p)

    def pipeline(design, mk, kind, seed):
        fold = np.zeros(n, int)
        for d in names:
            ii = np.where(ds == d)[0]
            for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(ii)):
                fold[ii[te]] = f
        oof = np.zeros(n)
        esc = {tol: np.zeros(n, int) for tol in TOLS}
        for f in range(5):
            te_idx, tr_idx = np.where(fold == f)[0], np.where(fold != f)[0]
            p_te = fit_pred(design, mk, tr_idx, te_idx)
            p_tr = np.zeros(len(tr_idx))
            for itr, ite in KFold(4, shuffle=True, random_state=seed + 100).split(tr_idx):
                p_tr[ite] = fit_pred(design, mk, tr_idx[itr], tr_idx[ite])
            cal = calibrator(kind, p_tr, wrong[tr_idx])
            p_te, p_trc = cal(p_te), cal(p_tr)
            oof[te_idx] = p_te
            acc_e_tr = Se[tr_idx].mean()
            cand = []
            for t in np.concatenate([[-np.inf], np.unique(np.quantile(p_trc, np.linspace(0, 1, 201))), [np.inf]]):
                e = p_trc > t
                cand.append((np.where(e, Se[tr_idx], Sc[tr_idx]).mean(), (Cc[tr_idx] + np.where(e, Ce[tr_idx], 0)).mean(), t))
            cand.append((acc_e_tr, Ce[tr_idx].mean(), None))
            for tol in TOLS:
                best = min([c for c in cand if c[0] >= acc_e_tr - tol], key=lambda c: c[1])
                esc[tol][te_idx] = 2 if best[2] is None else (p_te > best[2]).astype(int)
        res = dict(oof=oof, auc=roc_auc_score(wrong, oof), brier=((oof - wrong) ** 2).mean(), ece=ece_w(oof, wrong), ecem=ece_m(oof, wrong))
        for tol in TOLS:
            e = esc[tol]
            res[f"save{int(tol * 100)}"] = 1 - np.where(e == 2, Ce, Cc + np.where(e == 1, Ce, 0)).sum() / Ce.sum()
        return res

    def avg(configs):
        out = {}
        for name, (design, mk, kind) in configs.items():
            rs = [pipeline(design, mk, kind, s) for s in SEEDS]
            out[name] = {k: np.mean([r[k] for r in rs]) for k in ("auc", "brier", "ece", "ecem", "save2", "save5")}
            out[name]["oof0"] = rs[0]["oof"]
            print(name, "done", flush=True)
        return out

    L = [f"# Q2 + Q3: calibration and feature ablations (gpt-5 pair, {n} queries, seeds {SEEDS}); run {time.strftime('%Y-%m-%d %H:%M')}\n",
         f"Always-gpt-5 accuracy {Se.mean():.4f}, always-cheap {Sc.mean():.4f}, cheap wrong {wrong.mean():.1%}. AUROC/ECE/Brier from held-out predictions; savings use training-chosen thresholds (Q1 protocol).\n"]

    d_all = make_design(GROUPS["all 13 features"], True)
    q2 = avg({"V5 logistic raw": (d_all, logit_model, "raw"), "V5 logistic + Platt": (d_all, logit_model, "platt"),
              "V5 logistic + isotonic": (d_all, logit_model, "iso")})
    L += ["## Q2 calibration (V5 = dataset + length + all probability features)\n",
          "| calibration | AUROC | ECE10 | ECE equal-mass | Brier | saving @2pt | saving @5pt |", "|---|---|---|---|---|---|---|"]
    for k, v in q2.items():
        L.append(f"| {k} | {v['auc']:.3f} | {v['ece']:.3f} | {v['ecem']:.3f} | {v['brier']:.3f} | {v['save2']:.1%} | {v['save5']:.1%} |")
    for k in ("V5 logistic raw", "V5 logistic + isotonic"):
        p = q2[k]["oof0"]
        idx = np.minimum((p * 10).astype(int), 9)
        L += [f"\nReliability, {k} (seed 0, 10 equal-width bins):\n", "| bin | n | mean predicted | observed wrong rate |", "|---|---|---|---|"]
        for b in range(10):
            m = idx == b
            if m.any():
                L.append(f"| {b / 10:.1f}-{(b + 1) / 10:.1f} | {m.sum()} | {p[m].mean():.3f} | {wrong[m].mean():.3f} |")
    L += ["\nPer-dataset ECE10 (raw, seed 0):\n", "| dataset | n | cheap wrong | mean predicted | ECE10 |", "|---|---|---|---|---|"]
    p = q2["V5 logistic raw"]["oof0"]
    for d in names:
        m = ds == d
        L.append(f"| {d} | {m.sum()} | {wrong[m].mean():.3f} | {p[m].mean():.3f} | {ece_w(p[m], wrong[m]):.3f} |")

    cfg = {f"logistic, {g}": (make_design(cols, False), logit_model, "raw") for g, cols in GROUPS.items()}
    cfg["GBM, all 13 features + dataset + length"] = (d_all, gbm_model, "raw")
    cfg["logistic, dataset + length + all 13 (V5)"] = (d_all, logit_model, "raw")
    q3 = avg(cfg)
    L += ["\n## Q3 ablations (features z-scored within dataset; no dataset/length columns unless stated)\n",
          "| model, features | AUROC | Brier | ECE10 | saving @2pt | saving @5pt |", "|---|---|---|---|---|---|"]
    for k, v in q3.items():
        L.append(f"| {k} | {v['auc']:.3f} | {v['brier']:.3f} | {v['ece']:.3f} | {v['save2']:.1%} | {v['save5']:.1%} |")
    L.append(f"\nelapsed {time.time() - t0:.0f}s")
    text = "\n".join(L)
    print(text)
    open(a.out, "x", encoding="utf8").write(text)


if __name__ == "__main__":
    main()
