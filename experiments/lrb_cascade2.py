"""Cascade on LLMRouterBench: cheap model answers first, a post-answer signal decides whether to escalate to the expensive model.

Pair given by --cheap / --expensive (default Qwen3-8B -> gpt-5), over the non-judge datasets where both answered. Same analysis as lrb_cascade.py.
Post-answer signals that come free with the benchmark records (no logprobs exist in it):
  - completion tokens of the cheap answer (long reasoning often means a hard question), prompt tokens.
Estimators of P(cheap answer is wrong), cross-fitted 5 folds (same fold construction as lrb_baselines.py):
  V0 dataset only      : logistic regression on dataset one-hot (a task-type prior)
  V1 length only       : logistic regression on within-dataset z-scores of log completion tokens and log prompt tokens
  V2 dataset + length  : both
Policy: escalate when P(wrong) > tau. Cost = cheap cost (always paid) + expensive cost when escalated. Accuracy = expensive score
when escalated, else cheap score. Reference points: always cheap, always expensive, random escalation (analytic), oracle cascade
(escalate exactly when the cheap answer is wrong; an upper bound, not a target).
Reported (95% bootstrap over queries, 300 resamples): AUROC of P(wrong) for the cheap answer being wrong, ECE (10 equal-width bins)
and Brier of the cross-fitted probability, best accuracy at cost <= always-expensive, and max cost saving with accuracy within 1 / 2
points of always-expensive.
Usage: python experiments/lrb_cascade2.py --cheap Qwen3-8B --expensive gemini-2.5-flash --out runs/lrb/cascade_<pair>_<TS>.md
"""
import argparse
import collections
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMPACT = os.path.join(ROOT, "data", "llmrouterbench_compact.jsonl")
import argparse as _ap
_pre = _ap.ArgumentParser(add_help=False)
_pre.add_argument("--cheap", default="Qwen3-8B")
_pre.add_argument("--expensive", default="gpt-5")
CHEAP, EXP = _pre.parse_known_args()[0].cheap, _pre.parse_known_args()[0].expensive
FOLDS, SEED, NBOOT = 5, 0, 300


def load():
    tab = collections.defaultdict(dict)
    for line in open(COMPACT, encoding="utf8"):
        r = json.loads(line)
        if r["model"] in (CHEAP, EXP) and r["score"] is not None and not r["dataset"].startswith("arenahard"):
            tab[(r["dataset"], r["split"], r["model"])][r["index"]] = (
                float(r["score"]), float(r["cost"] or 0.0), float(r["ptok"] or 0), float(r["ctok"] or 0))
    keys, rows = [], []
    ds_sp = sorted({(d, s) for d, s, _ in tab})
    for d, s in ds_sp:
        if (d, s, CHEAP) not in tab or (d, s, EXP) not in tab:
            continue
        common = sorted(set(tab[(d, s, CHEAP)]) & set(tab[(d, s, EXP)]))
        for i in common:
            keys.append((d, s, i))
            rows.append(tab[(d, s, CHEAP)][i] + tab[(d, s, EXP)][i])
    A = np.array(rows)
    return keys, dict(Sc=A[:, 0], Cc=A[:, 1], Pc=A[:, 2], Tc=A[:, 3], Se=A[:, 4], Ce=A[:, 5])


def ece10(p, y):
    idx = np.minimum((p * 10).astype(int), 9)
    return sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(10) if (idx == b).any())


def estimate(feat_fn, ds_names, fold, wrong):
    """Cross-fitted P(wrong) with logistic regression on features built by feat_fn(train_mask, all_mask)."""
    p = np.zeros(len(wrong))
    for f in range(FOLDS):
        tr, te = fold != f, fold == f
        X = feat_fn(tr)
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], wrong[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cheap", default="Qwen3-8B")
    ap.add_argument("--expensive", default="gpt-5")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit("exists; choose a new name")
    t0 = time.time()
    keys, D = load()
    n = len(keys)
    ds = np.array([f"{k[0]}/{k[1]}" for k in keys])
    names = sorted(set(ds))
    fold = np.zeros(n, dtype=int)
    for d in names:
        ii = np.where(ds == d)[0]
        for f, (_, te) in enumerate(KFold(FOLDS, shuffle=True, random_state=SEED).split(ii)):
            fold[ii[te]] = f
    Sc, Se, Cc, Ce = D["Sc"], D["Se"], D["Cc"], D["Ce"]
    wrong = (Sc < 0.5).astype(int)
    onehot = np.stack([(ds == d).astype(float) for d in names], 1)
    lt, lp = np.log1p(D["Tc"]), np.log1p(D["Pc"])

    def zfeat(tr):
        Z = np.zeros((n, 2))
        for d in names:
            m = ds == d
            for j, v in enumerate((lt, lp)):
                mu, sd = v[tr & m].mean(), v[tr & m].std() + 1e-9
                Z[m, j] = (v[m] - mu) / sd
        return Z

    variants = {
        "V0 dataset only": lambda tr: onehot,
        "V1 length only": lambda tr: zfeat(tr),
        "V2 dataset + length": lambda tr: np.hstack([onehot, zfeat(tr)]),
    }
    probs = {k: estimate(fn, names, fold, wrong) for k, fn in variants.items()}
    print("probabilities done", flush=True)

    acc_e, cost_e = Se.mean(), Ce.mean()

    def sweep(p, ix):
        taus = np.concatenate([[-np.inf], np.unique(np.quantile(p[ix], np.linspace(0, 1, 201))), [np.inf]])
        acc, cost = [], []
        for t in taus:
            esc = p[ix] > t
            acc.append(np.where(esc, Se[ix], Sc[ix]).mean())
            cost.append((Cc[ix] + np.where(esc, Ce[ix], 0.0)).mean())
        return np.array(acc), np.array(cost)

    def summ(p, ix, tol):
        acc, cost = sweep(p, ix)
        ae, ce = Se[ix].mean(), Ce[ix].mean()
        best_acc = acc[cost <= ce + 1e-12].max() if (cost <= ce + 1e-12).any() else float("nan")
        ok = acc >= ae - tol
        return best_acc, (1 - cost[ok].min() / ce) if ok.any() else float("nan")

    rng = np.random.default_rng(SEED)
    all_ix = np.arange(n)
    L = [f"# Cascade: {CHEAP} first, escalate to {EXP} on a post-answer signal\n",
         f"{n} queries, datasets {names}; cross-fitted {FOLDS} folds; run {time.strftime('%Y-%m-%d %H:%M')}.\n",
         f"Always cheap: accuracy {Sc.mean():.4f}, cost/query {Cc.mean():.6f}. Always expensive: accuracy {acc_e:.4f}, cost/query {cost_e:.6f}. "
         f"Cheap answer wrong in {wrong.mean():.1%} of queries.\n",
         "| signal | AUROC (cheap wrong) [95% CI] | ECE10 | Brier | best accuracy at cost <= always-expensive [95% CI] | max saving, accuracy >= exp - 1pt [95% CI] | same, -2pt |",
         "|---|---|---|---|---|---|---|"]
    for name, p in probs.items():
        auc = roc_auc_score(wrong, p)
        alo, ahi = np.percentile([roc_auc_score(wrong[ix], p[ix]) for ix in (rng.integers(0, n, n) for _ in range(NBOOT))], [2.5, 97.5])
        b1, s1 = summ(p, all_ix, 0.01)
        _, s2 = summ(p, all_ix, 0.02)
        boots = np.array([summ(p, rng.integers(0, n, n), 0.01) for _ in range(NBOOT)])
        blo, bhi = np.nanpercentile(boots[:, 0], [2.5, 97.5])
        slo, shi = np.nanpercentile(boots[:, 1], [2.5, 97.5])
        L.append(f"| {name} | {auc:.3f} [{alo:.3f}, {ahi:.3f}] | {ece10(p, wrong):.3f} | {((p - wrong) ** 2).mean():.3f} | "
                 f"{b1:.4f} [{blo:.4f}, {bhi:.4f}] | {s1:.1%} [{slo:.1%}, {shi:.1%}] | {s2:.1%} |")
    orc = np.where(wrong == 1, 1.0, 0.0)
    ob, os1 = summ(orc * 1.0 - 0.5, all_ix, 0.01)
    L.append(f"| oracle cascade (escalate iff cheap wrong) | 1.000 | - | - | {ob:.4f} | {os1:.1%} | - |")
    for tol in (0.01, 0.02):
        q = max(0.0, (acc_e - tol - Sc.mean()) / (Se.mean() - Sc.mean()))
        cost_r = Cc.mean() + q * Ce.mean()
        L.append(f"\nRandom escalation needs q={q:.2f} to stay within {tol * 100:.0f}pt of always-expensive: cost saving {1 - cost_r / cost_e:+.1%}.")
    L += ["\n## Per dataset\n", "| dataset | n | cheap wrong | acc cheap | acc exp | mean cheap completion tokens |", "|---|---|---|---|---|---|"]
    for d in names:
        m = ds == d
        L.append(f"| {d} | {m.sum()} | {wrong[m].mean():.3f} | {Sc[m].mean():.3f} | {Se[m].mean():.3f} | {D['Tc'][m].mean():.0f} |")
    L.append(f"\nelapsed {time.time() - t0:.0f}s")
    text = "\n".join(L)
    print(text)
    open(a.out, "x", encoding="utf8").write(text)


if __name__ == "__main__":
    main()
