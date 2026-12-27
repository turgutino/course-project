"""Cascade with the cheap model's OWN token-probability features (from lrb_logprob.py) vs free signals vs dataset prior.

Cheap = Qwen3-8B, expensive = --expensive. Cross-fitted 5 folds (same fold rule as lrb_baselines.py). Estimator: logistic regression of
'cheap answer wrong' (score < 0.5) on the listed features, z-scored within dataset with training-fold statistics.
Signals (fixed before looking): V0 dataset prior; V1 length (log completion tokens, log prompt tokens); V3 token-probability features
only; V4 length + probability features; V5 dataset + length + probability features.
Policy: escalate when P(wrong) > tau; cost = cheap cost + expensive cost on escalation.
Reported (bootstrap over queries, 300 resamples): AUROC, ECE10, Brier of P(wrong); best accuracy at 25 / 50 / 75 / 100% of the
always-expensive cost; max cost saving with accuracy within 1 / 2 / 5 points of always-expensive. Queries whose output could not be scored
(empty output) are dropped and counted.
Usage: python experiments/lrb_cascade3.py --feat runs/lrb/logprob_qwen3-8b_<TS>.jsonl --expensive gpt-5 --out runs/lrb/cascade3_<pair>_<TS>.md
"""
import argparse
import collections
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMPACT = os.path.join(ROOT, "data", "llmrouterbench_compact.jsonl")
CHEAP = "Qwen3-8B"
FOLDS, SEED, NBOOT = 5, 0, 300
PROB_FEATS = ["mean_lp", "min_lp", "p05_lp", "frac_p_lt_half", "mean_ent", "mean_margin",
              "tail_mean_lp", "tail_min_lp", "tail_p05_lp", "tail_frac_p_lt_half", "tail_mean_ent", "tail_mean_margin", "truncated"]


def ece10(p, y):
    idx = np.minimum((p * 10).astype(int), 9)
    return sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(10) if (idx == b).any())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", required=True)
    ap.add_argument("--expensive", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit("exists")
    t0 = time.time()
    feat = {}
    n_err = 0
    for l in open(a.feat, encoding="utf8"):
        r = json.loads(l)
        if "error" in r:
            n_err += 1
            continue
        feat[(r["dataset"], r["split"], r["index"])] = r
    tab = collections.defaultdict(dict)
    for line in open(COMPACT, encoding="utf8"):
        r = json.loads(line)
        if r["model"] in (CHEAP, a.expensive) and r["score"] is not None and not r["dataset"].startswith("arenahard"):
            tab[(r["dataset"], r["split"], r["model"])][r["index"]] = (float(r["score"]), float(r["cost"] or 0), float(r["ptok"] or 0), float(r["ctok"] or 0))
    keys, rows, F = [], [], []
    for d, s in sorted({(d, s) for d, s, _ in tab}):
        if (d, s, CHEAP) not in tab or (d, s, a.expensive) not in tab:
            continue
        for i in sorted(set(tab[(d, s, CHEAP)]) & set(tab[(d, s, a.expensive)])):
            if (d, s, i) in feat:
                keys.append((d, s, i))
                rows.append(tab[(d, s, CHEAP)][i] + tab[(d, s, a.expensive)][i])
                F.append([feat[(d, s, i)][k] for k in PROB_FEATS])
    A, F = np.array(rows), np.array(F)
    n = len(keys)
    Sc, Cc, Pc, Tc, Se, Ce = A[:, 0], A[:, 1], A[:, 2], A[:, 3], A[:, 4], A[:, 5]
    ds = np.array([f"{k[0]}/{k[1]}" for k in keys])
    names = sorted(set(ds))
    fold = np.zeros(n, dtype=int)
    for d in names:
        ii = np.where(ds == d)[0]
        for f, (_, te) in enumerate(KFold(FOLDS, shuffle=True, random_state=SEED).split(ii)):
            fold[ii[te]] = f
    wrong = (Sc < 0.5).astype(int)
    onehot = np.stack([(ds == d).astype(float) for d in names], 1)

    def zmat(cols, tr):
        Z = np.zeros((n, cols.shape[1]))
        for d in names:
            m = ds == d
            mu, sd = cols[tr & m].mean(0), cols[tr & m].std(0) + 1e-9
            Z[m] = np.clip((cols[m] - mu) / sd, -5, 5)
        return Z

    length = np.stack([np.log1p(Tc), np.log1p(Pc)], 1)
    variants = {
        "V0 dataset prior": lambda tr: onehot,
        "V1 length": lambda tr: zmat(length, tr),
        "V3 token-probability features": lambda tr: zmat(F, tr),
        "V4 length + probability": lambda tr: np.hstack([zmat(length, tr), zmat(F, tr)]),
        "V5 dataset + length + probability": lambda tr: np.hstack([onehot, zmat(length, tr), zmat(F, tr)]),
    }
    probs = {}
    for name, fn in variants.items():
        p = np.zeros(n)
        for f in range(FOLDS):
            tr, te = fold != f, fold == f
            X = fn(tr)
            p[te] = LogisticRegression(C=1.0, max_iter=3000).fit(X[tr], wrong[tr]).predict_proba(X[te])[:, 1]
        probs[name] = p
        print(name, "done", flush=True)

    acc_e, cost_e = Se.mean(), Ce.mean()

    def sweep(p, ix):
        taus = np.concatenate([[-np.inf], np.unique(np.quantile(p[ix], np.linspace(0, 1, 201))), [np.inf]])
        acc, cost = [], []
        for t in taus:
            esc = p[ix] > t
            acc.append(np.where(esc, Se[ix], Sc[ix]).mean())
            cost.append((Cc[ix] + np.where(esc, Ce[ix], 0.0)).mean())
        return np.array(acc), np.array(cost)

    def metrics(p, ix):
        acc, cost = sweep(p, ix)
        ae, ce = Se[ix].mean(), Ce[ix].mean()
        res = []
        for frac in (0.25, 0.5, 0.75, 1.0):
            ok = cost <= frac * ce + 1e-12
            res.append(acc[ok].max() if ok.any() else np.nan)
        for tol in (0.01, 0.02, 0.05):
            ok = acc >= ae - tol
            res.append(1 - cost[ok].min() / ce if ok.any() else np.nan)
        return np.array(res)

    rng = np.random.default_rng(SEED)
    allx = np.arange(n)
    L = [f"# Cascade with own-token-probability features: {CHEAP} -> {a.expensive}\n",
         f"{n} queries ({n_err} unscored outputs dropped), datasets {names}; cross-fitted {FOLDS} folds; run {time.strftime('%Y-%m-%d %H:%M')}.\n",
         f"Always cheap: accuracy {Sc.mean():.4f}, cost/query {Cc.mean():.6f}. Always expensive: accuracy {acc_e:.4f}, cost/query {cost_e:.6f}. Cheap wrong: {wrong.mean():.1%}.\n",
         "| signal | AUROC [95% CI] | ECE10 | Brier | acc @25% cost | acc @50% | acc @75% | acc @100% | saving within 1pt [95% CI] | within 2pt | within 5pt |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, p in probs.items():
        m = metrics(p, allx)
        boots = np.array([metrics(p, rng.integers(0, n, n)) for _ in range(NBOOT)])
        lo, hi = np.nanpercentile(boots[:, 4], [2.5, 97.5])
        alo, ahi = np.percentile([roc_auc_score(wrong[ix], p[ix]) for ix in (rng.integers(0, n, n) for _ in range(NBOOT))], [2.5, 97.5])
        L.append(f"| {name} | {roc_auc_score(wrong, p):.3f} [{alo:.3f}, {ahi:.3f}] | {ece10(p, wrong):.3f} | {((p - wrong) ** 2).mean():.3f} | "
                 f"{m[0]:.3f} | {m[1]:.3f} | {m[2]:.3f} | {m[3]:.3f} | {m[4]:.1%} [{lo:.1%}, {hi:.1%}] | {m[5]:.1%} | {m[6]:.1%} |")
    L.append(f"\nReference: always-cheap accuracy {Sc.mean():.3f} at {Cc.mean() / cost_e:.1%} of the expensive cost; always-expensive {acc_e:.3f} at 100%.")
    L.append(f"\nelapsed {time.time() - t0:.0f}s")
    text = "\n".join(L)
    print(text)
    open(a.out, "x", encoding="utf8").write(text)


if __name__ == "__main__":
    main()
