"""Simple routers on LLMRouterBench, cross-fitted, with bootstrap CIs. CPU only.

Inputs (same folder layout locally and on the server, ROOT = parent of experiments/):
  data/llmrouterbench_compact.jsonl   (dataset, split, model, index, score, cost, ...)
  data/llmrouterbench_queries.jsonl   (dataset, split, index, origin_query, prompt)
Alignment key: (dataset, split, index), verified in runs_lrb/align_check_20261022.md.

Setting L (accuracy first, pool of the 20 lightweight models of the paper): every dataset/split where all 20 models answered,
  excluding the arenahard* sets (LLM-judge, non-binary scores). Routers: random, best single, dataset lookup, kNN on TF-IDF of
  the prompt, oracle. Router quality is measured on queries NEVER used for fitting (5-fold cross-fitting within each dataset).
Setting P (accuracy vs cost, one cheap and one expensive model: Qwen3-8B and gpt-5): routers choose ONE model from the query only
  (pre-answer signal, no cascade, cost = chosen model's billed cost). Routers: always cheap, always expensive, dataset lookup,
  kNN, oracle. A threshold on the predicted gain traces an accuracy-cost curve.

Fixed choices (before looking at results): k = 20, TF-IDF 1-2 grams (min_df 2, sublinear), 5 folds, seed 0, 1000 bootstrap
resamples over queries, 95% percentile intervals. Metrics: query-weighted accuracy, macro (mean over datasets), recovered share
rho = (router - best single) / (oracle - best single).
Usage: python experiments/lrb_baselines.py --setting L|P --out runs_lrb/baselines_L.md
"""
import argparse
import collections
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMPACT = os.path.join(ROOT, "data", "llmrouterbench_compact.jsonl")
QUERIES = os.path.join(ROOT, "data", "llmrouterbench_queries.jsonl")
LIGHT = ["DeepHermes-3-Llama-3-8B-Preview", "DeepSeek-R1-0528-Qwen3-8B", "DeepSeek-R1-Distill-Qwen-7B", "Fin-R1",
         "GLM-Z1-9B-0414", "Intern-S1-mini", "Llama-3.1-8B-Instruct", "Llama-3.1-8B-UltraMedical",
         "Llama-3.1-Nemotron-Nano-8B-v1", "MiMo-7B-RL-0530", "MiniCPM4.1-8B", "NVIDIA-Nemotron-Nano-9B-v2",
         "OpenThinker3-7B", "Qwen2.5-Coder-7B-Instruct", "Qwen3-8B", "cogito-v1-preview-llama-8B", "gemma-2-9b-it",
         "glm-4-9b-chat", "granite-3.3-8b-instruct", "internlm3-8b-instruct"]
CHEAP, EXPENSIVE = "Qwen3-8B", "gpt-5"
K, FOLDS, SEED, NBOOT = 20, 5, 0, 1000


def load_matrix(models, min_models=None):
    """-> keys list, S (n x m scores), C (n x m costs), over complete cases per (dataset, split)."""
    tab = collections.defaultdict(lambda: collections.defaultdict(dict))
    mset = set(models)
    for line in open(COMPACT, encoding="utf8"):
        r = json.loads(line)
        if r["model"] in mset and r["score"] is not None and not r["dataset"].startswith("arenahard"):
            tab[(r["dataset"], r["split"])][r["model"]][r["index"]] = (float(r["score"]), float(r["cost"] or 0.0))
    keys, S, C = [], [], []
    for ds_sp, per_model in sorted(tab.items()):
        if len(per_model) < len(models):
            continue
        common = set.intersection(*[set(per_model[m]) for m in models])
        for idx in sorted(common):
            keys.append((ds_sp[0], ds_sp[1], idx))
            S.append([per_model[m][idx][0] for m in models])
            C.append([per_model[m][idx][1] for m in models])
    return keys, np.array(S, dtype=np.float64), np.array(C, dtype=np.float64)


def load_texts(keys):
    want = set(keys)
    txt = {}
    for line in open(QUERIES, encoding="utf8"):
        r = json.loads(line)
        k = (r["dataset"], r["split"], r["index"])
        if k in want:
            txt[k] = r["prompt"] or r["origin_query"]
    return [txt[k] for k in keys]


def make_folds(keys):
    ds = np.array([f"{k[0]}/{k[1]}" for k in keys])
    fold = np.zeros(len(keys), dtype=int)
    for d in sorted(set(ds)):
        ii = np.where(ds == d)[0]
        for f, (_, te) in enumerate(KFold(FOLDS, shuffle=True, random_state=SEED).split(ii)):
            fold[ii[te]] = f
    return ds, fold


def knn_predict(texts, S_target, fold, k=K):
    """Cross-fitted kNN predictions: for each query, weighted mean of the target columns of its k nearest TRAIN neighbours."""
    n = len(texts)
    pred = np.zeros_like(S_target)
    for f in range(FOLDS):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000, dtype=np.float32)
        Xtr = vec.fit_transform([texts[i] for i in tr])
        Xte = vec.transform([texts[i] for i in te])
        for s in range(0, len(te), 400):
            sims = (Xte[s:s + 400] @ Xtr.T).toarray()
            nb = np.argpartition(-sims, k, axis=1)[:, :k]
            w = np.take_along_axis(sims, nb, axis=1) + 1e-6
            pred[te[s:s + 400]] = (S_target[tr][nb] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
        print(f"  knn fold {f + 1}/{FOLDS} done", flush=True)
    return pred


def boot_ci(stat_fn, n, rng, nboot=NBOOT):
    vals = np.array([stat_fn(rng.integers(0, n, n)) for _ in range(nboot)])
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def setting_L(out):
    t0 = time.time()
    keys, S, C = load_matrix(LIGHT)
    n, m = S.shape
    ds, fold = make_folds(keys)
    texts = load_texts(keys)
    print(f"L: {n} queries, {m} models, {len(set(ds))} datasets", flush=True)
    cost_mean = C.mean(0)

    chosen = {k: np.zeros(n) for k in ("random", "best_single", "lookup", "knn", "oracle")}
    chosen["random"] = S.mean(1)
    chosen["oracle"] = S.max(1)
    pred = knn_predict(texts, S, fold)
    for f in range(FOLDS):
        tr, te = fold != f, fold == f
        best = int(np.argmax(S[tr].mean(0)))
        chosen["best_single"][te] = S[te, best]
        for d in sorted(set(ds)):
            dtr, dte = tr & (ds == d), te & (ds == d)
            if dte.any():
                means = S[dtr].mean(0)
                top = np.where(means >= means.max() - 1e-12)[0]
                j = top[np.argmin(cost_mean[top])]
                chosen["lookup"][dte] = S[dte, j]
    kn = pred.max(1, keepdims=True)
    tie = np.where(pred >= kn - 1e-12, 1, 0)
    pick = np.argmax(np.where(tie == 1, -cost_mean[None, :], -np.inf), axis=1)
    chosen["knn"] = S[np.arange(n), pick]

    rng = np.random.default_rng(SEED)
    names = ["random", "best_single", "lookup", "knn", "oracle"]
    acc = {k: chosen[k].mean() for k in names}
    macro = {k: np.mean([chosen[k][ds == d].mean() for d in sorted(set(ds))]) for k in names}
    lines = [f"# Setting L: 20 light models, accuracy first (cross-fitted, {FOLDS} folds, k={K})\n",
             f"{n} queries, {len(set(ds))} dataset/splits, run {time.strftime('%Y-%m-%d %H:%M')}.\n",
             "| router | accuracy (query-weighted) | macro over datasets | minus best single [95% CI] | recovered share rho [95% CI] |",
             "|---|---|---|---|---|"]
    gap = acc["oracle"] - acc["best_single"]
    for k in names:
        d_fn = lambda ix, k=k: chosen[k][ix].mean() - chosen["best_single"][ix].mean()
        lo, hi = boot_ci(d_fn, n, rng)
        r_fn = lambda ix, k=k: (chosen[k][ix].mean() - chosen["best_single"][ix].mean()) / max(1e-9, chosen["oracle"][ix].mean() - chosen["best_single"][ix].mean())
        rlo, rhi = boot_ci(r_fn, n, rng)
        lines.append(f"| {k} | {acc[k]:.4f} | {macro[k]:.4f} | {acc[k] - acc['best_single']:+.4f} [{lo:+.4f}, {hi:+.4f}] | "
                     f"{(acc[k] - acc['best_single']) / gap:.3f} [{rlo:.3f}, {rhi:.3f}] |")
    for a, b in (("knn", "lookup"), ("lookup", "best_single")):
        lo, hi = boot_ci(lambda ix: chosen[a][ix].mean() - chosen[b][ix].mean(), n, rng)
        lines.append(f"\nPaired difference {a} - {b}: {acc[a] - acc[b]:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    lines += ["\n## Per dataset (accuracy)\n", "| dataset | n | best single | lookup | knn | oracle |", "|---|---|---|---|---|---|"]
    for d in sorted(set(ds)):
        mk = ds == d
        lines.append(f"| {d} | {mk.sum()} | {chosen['best_single'][mk].mean():.3f} | {chosen['lookup'][mk].mean():.3f} | "
                     f"{chosen['knn'][mk].mean():.3f} | {chosen['oracle'][mk].mean():.3f} |")
    lines.append(f"\nelapsed {time.time() - t0:.0f}s")
    return "\n".join(lines)


def curve(g, Sc, Se, Cc, Ce, ix):
    """Accuracy/cost over thresholds on predicted gain g (route to expensive when g > tau)."""
    gg = g[ix]
    taus = np.concatenate([[-np.inf], np.unique(np.quantile(gg, np.linspace(0, 1, 201))), [np.inf]])
    acc, cost = [], []
    for t in taus:
        r = gg > t
        acc.append(np.where(r, Se[ix], Sc[ix]).mean())
        cost.append(np.where(r, Ce[ix], Cc[ix]).mean())
    return np.array(acc), np.array(cost)


def summary(g, Sc, Se, Cc, Ce, ix, tol):
    acc, cost = curve(g, Sc, Se, Cc, Ce, ix)
    acc_e, cost_e = Se[ix].mean(), Ce[ix].mean()
    ok_cost = cost <= cost_e + 1e-12
    best_acc_at_exp_cost = acc[ok_cost].max()
    ok_acc = acc >= acc_e - tol
    saving = 1 - cost[ok_acc].min() / cost_e if ok_acc.any() else float("nan")
    return best_acc_at_exp_cost, saving


def setting_P(out):
    t0 = time.time()
    keys, S, C = load_matrix([CHEAP, EXPENSIVE])
    n = len(keys)
    ds, fold = make_folds(keys)
    texts = load_texts(keys)
    Sc, Se, Cc, Ce = S[:, 0], S[:, 1], C[:, 0], C[:, 1]
    print(f"P: {n} queries, datasets {sorted(set(ds))}", flush=True)
    diff = (Se - Sc)[:, None]
    g_knn = knn_predict(texts, diff, fold)[:, 0]
    g_lookup = np.zeros(n)
    for f in range(FOLDS):
        tr, te = fold != f, fold == f
        for d in sorted(set(ds)):
            dtr, dte = tr & (ds == d), te & (ds == d)
            if dte.any():
                g_lookup[dte] = (Se[dtr] - Sc[dtr]).mean()
    g_oracle = np.where(Se > Sc, 1.0, -1.0)
    rng = np.random.default_rng(SEED)
    all_ix = np.arange(n)
    lines = [f"# Setting P: {CHEAP} (cheap) vs {EXPENSIVE} (expensive), one model per query from the query only\n",
             f"{n} queries over {sorted(set(ds))}, cross-fitted {FOLDS} folds, k={K}; cost = benchmark billed cost; run {time.strftime('%Y-%m-%d %H:%M')}.\n",
             f"Always cheap: accuracy {Sc.mean():.4f}, cost/query {Cc.mean():.6f}. Always expensive: accuracy {Se.mean():.4f}, cost/query {Ce.mean():.6f}.\n",
             "| router | best accuracy at cost <= always-expensive [95% CI] | gain over always-expensive | max cost saving with accuracy >= expensive - 1pt [95% CI] | same, -2pt |",
             "|---|---|---|---|---|"]
    for name, g in (("lookup (dataset)", g_lookup), ("kNN", g_knn), ("oracle (pre-answer)", g_oracle)):
        a1, s1 = summary(g, Sc, Se, Cc, Ce, all_ix, 0.01)
        _, s2 = summary(g, Sc, Se, Cc, Ce, all_ix, 0.02)
        boots = np.array([summary(g, Sc, Se, Cc, Ce, rng.integers(0, n, n), 0.01) for _ in range(300)])
        alo, ahi = np.nanpercentile(boots[:, 0], [2.5, 97.5])
        slo, shi = np.nanpercentile(boots[:, 1], [2.5, 97.5])
        lines.append(f"| {name} | {a1:.4f} [{alo:.4f}, {ahi:.4f}] | {a1 - Se.mean():+.4f} | {s1:.1%} [{slo:.1%}, {shi:.1%}] | {s2:.1%} |")
    lines += ["\n## Per dataset\n", "| dataset | n | acc cheap | acc expensive | oracle acc | cost ratio cheap/exp |", "|---|---|---|---|---|---|"]
    for d in sorted(set(ds)):
        mk = ds == d
        lines.append(f"| {d} | {mk.sum()} | {Sc[mk].mean():.3f} | {Se[mk].mean():.3f} | {np.maximum(Sc[mk], Se[mk]).mean():.3f} | {Cc[mk].sum() / Ce[mk].sum():.2f} |")
    lines.append(f"\nelapsed {time.time() - t0:.0f}s")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=["L", "P"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; choose a new name (never overwrites)")
    text = setting_L(a.out) if a.setting == "L" else setting_P(a.out)
    print(text)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "x", encoding="utf8").write(text)
