"""Q1: honest operating point for the cascade (threshold chosen on training data only), multi-seed. CPU only.

See experiments/CARDS.md, card "Q1 / E2b". Cheap = Qwen3-8B; expensive = --expensive.
For each fold-seed and outer fold: training queries get out-of-fold P(cheap wrong) by an inner 4-fold cross-fit; the threshold is the
cheapest one whose TRAINING accuracy reaches (always-expensive training accuracy - tol) (fallback: call the expensive model only);
it is applied to the held-out fold; realised accuracy and cost are pooled over the held-out folds.
Usage: python experiments/lrb_honest.py --feat runs/lrb/logprob_qwen3-8b_20261024_154017.jsonl --out runs/lrb/honest_<TS>.md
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
EXPENSIVE = ["gpt-5", "gpt-5-chat", "gemini-2.5-flash"]
SEEDS, TOLS, NBOOT = [0, 1, 2, 3, 4], [0.01, 0.02, 0.05], 1000
PROB_FEATS = ["mean_lp", "min_lp", "p05_lp", "frac_p_lt_half", "mean_ent", "mean_margin",
              "tail_mean_lp", "tail_min_lp", "tail_p05_lp", "tail_frac_p_lt_half", "tail_mean_ent", "tail_mean_margin", "truncated"]


def load_pair(expensive, feat):
    tab = collections.defaultdict(dict)
    for line in open(COMPACT, encoding="utf8"):
        r = json.loads(line)
        if r["model"] in (CHEAP, expensive) and r["score"] is not None and not r["dataset"].startswith("arenahard"):
            tab[(r["dataset"], r["split"], r["model"])][r["index"]] = (float(r["score"]), float(r["cost"] or 0), float(r["ptok"] or 0), float(r["ctok"] or 0))
    keys, rows, F = [], [], []
    for d, s in sorted({(d, s) for d, s, _ in tab}):
        if (d, s, CHEAP) not in tab or (d, s, expensive) not in tab:
            continue
        for i in sorted(set(tab[(d, s, CHEAP)]) & set(tab[(d, s, expensive)])):
            if (d, s, i) in feat:
                keys.append((d, s, i))
                rows.append(tab[(d, s, CHEAP)][i] + tab[(d, s, expensive)][i])
                F.append([feat[(d, s, i)][k] for k in PROB_FEATS])
    return keys, np.array(rows), np.array(F)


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
    L = ["# Q1: honest operating point (threshold chosen on training data only)\n",
         f"Seeds {SEEDS}, outer 5 folds, inner 4-fold cross-fit; run {time.strftime('%Y-%m-%d %H:%M')}. Shortfall = always-expensive accuracy minus realised accuracy, in points (positive = we lost accuracy; the target was tol). Saving = 1 - realised cost / always-expensive cost.\n"]

    for exp in EXPENSIVE:
        keys, A, F = load_pair(exp, feat)
        n = len(keys)
        Sc, Cc, Pc, Tc, Se, Ce = A.T[:6]
        ds = np.array([f"{k[0]}/{k[1]}" for k in keys])
        names = sorted(set(ds))
        wrong = (Sc < 0.5).astype(int)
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

        def design(v, tr_idx):
            if v == "V0 prior":
                return onehot
            if v == "V1 length":
                return zmat(length, tr_idx)
            if v == "V3 probability":
                return zmat(F, tr_idx)
            return np.hstack([onehot, zmat(length, tr_idx), zmat(F, tr_idx)])      # V5 all

        def fitpred(v, tr_idx, te_idx):
            X = design(v, tr_idx)
            return LogisticRegression(C=1.0, max_iter=3000).fit(X[tr_idx], wrong[tr_idx]).predict_proba(X[te_idx])[:, 1]

        variants = ["V0 prior", "V1 length", "V3 probability", "V5 all"]
        cell = collections.defaultdict(lambda: collections.defaultdict(list))      # (variant, tol) -> metric -> per seed
        esc_seed0 = {}                                                                # (variant, tol) -> escalate decisions (bool, -1 = expensive only)
        oof0 = {}
        for seed in SEEDS:
            fold = np.zeros(n, int)
            for d in names:
                ii = np.where(ds == d)[0]
                for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(ii)):
                    fold[ii[te]] = f
            for v in variants:
                esc = {tol: np.zeros(n, int) for tol in TOLS}         # 1 escalate after cheap, 0 keep cheap, 2 expensive only
                oof = np.zeros(n)
                for f in range(5):
                    te_idx = np.where(fold == f)[0]
                    tr_idx = np.where(fold != f)[0]
                    p_te = fitpred(v, tr_idx, te_idx)
                    oof[te_idx] = p_te
                    p_tr = np.zeros(len(tr_idx))
                    for itr, ite in KFold(4, shuffle=True, random_state=seed + 100).split(tr_idx):
                        p_tr[ite] = fitpred(v, tr_idx[itr], tr_idx[ite])
                    acc_e_tr = Se[tr_idx].mean()
                    taus = np.unique(np.quantile(p_tr, np.linspace(0, 1, 201)))
                    cand = []
                    for t in np.concatenate([[-np.inf], taus, [np.inf]]):
                        e = p_tr > t
                        cand.append((np.where(e, Se[tr_idx], Sc[tr_idx]).mean(), (Cc[tr_idx] + np.where(e, Ce[tr_idx], 0)).mean(), t))
                    cand.append((acc_e_tr, Ce[tr_idx].mean(), None))                  # expensive only
                    for tol in TOLS:
                        ok = [c for c in cand if c[0] >= acc_e_tr - tol]
                        best = min(ok, key=lambda c: c[1])
                        if best[2] is None:
                            esc[tol][te_idx] = 2
                        else:
                            esc[tol][te_idx] = (p_te > best[2]).astype(int)
                for tol in TOLS:
                    e = esc[tol]
                    acc = np.where(e == 2, Se, np.where(e == 1, Se, Sc)).mean()
                    cost = np.where(e == 2, Ce, Cc + np.where(e == 1, Ce, 0)).sum()
                    cell[(v, tol)]["short"].append((Se.mean() - acc) * 100)
                    cell[(v, tol)]["save"].append(1 - cost / Ce.sum())
                    if seed == 0:
                        esc_seed0[(v, tol)] = e.copy()
                if seed == 0:
                    oof0[v] = oof
            print(exp, "seed", seed, "done", flush=True)

        rng = np.random.default_rng(0)
        L += [f"\n## Cheap {CHEAP} -> {exp}  ({n} queries; always-expensive accuracy {Se.mean():.4f}, always-cheap {Sc.mean():.4f}, cheap wrong {wrong.mean():.1%})\n",
              "| signal | tol (pts) | realised shortfall (pts) mean [min, max] | realised saving mean +- sd (5 seeds) | saving bootstrap CI (seed 0) |", "|---|---|---|---|---|"]
        for v in variants:
            for tol in TOLS:
                sh, sv = np.array(cell[(v, tol)]["short"]), np.array(cell[(v, tol)]["save"])
                e = esc_seed0[(v, tol)]
                boots = []
                for _ in range(NBOOT):
                    ix = rng.integers(0, n, n)
                    boots.append(1 - np.where(e[ix] == 2, Ce[ix], Cc[ix] + np.where(e[ix] == 1, Ce[ix], 0)).sum() / Ce[ix].sum())
                lo, hi = np.percentile(boots, [2.5, 97.5])
                L.append(f"| {v} | {tol * 100:.0f} | {sh.mean():+.2f} [{sh.min():+.2f}, {sh.max():+.2f}] | {sv.mean():+.1%} +- {sv.std():.1%} | [{lo:+.1%}, {hi:+.1%}] |")
        L += ["\nPer-dataset AUROC of P(cheap wrong) (5-fold out-of-fold, seed 0):\n", "| dataset | n | cheap wrong | " + " | ".join(variants[1:]) + " |", "|---|---|---|" + "---|" * (len(variants) - 1)]
        for d in names:
            m = ds == d
            aucs = [roc_auc_score(wrong[m], oof0[v][m]) if 0 < wrong[m].sum() < m.sum() else float("nan") for v in variants[1:]]
            L.append(f"| {d} | {m.sum()} | {wrong[m].mean():.3f} | " + " | ".join(f"{x:.3f}" for x in aucs) + " |")
    L.append(f"\nelapsed {time.time() - t0:.0f}s")
    text = "\n".join(L)
    print(text)
    open(a.out, "x", encoding="utf8").write(text)


if __name__ == "__main__":
    main()
