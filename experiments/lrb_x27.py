"""X27: honest dataset-only cost-aware direct router over many cheap / expensive pairs of LLMRouterBench. See CARDS.md card X27.
Usage (course-project folder): python experiments/lrb_x27.py --out runs/lrb/x27_<TS>.md
"""
import argparse
import collections
import json
import os
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.model_selection import KFold

from routerkit.data import PairData
from routerkit.direct import direct_outcome, direct_scores

CHEAP = ["Qwen3-8B", "DeepSeek-R1-0528-Qwen3-8B", "NVIDIA-Nemotron-Nano-9B-v2", "Intern-S1-mini", "DeepSeek-R1-Distill-Qwen-7B"]
EXPENSIVE = ["gpt-5", "gemini-2.5-pro", "deepseek-v3-0324", "qwen3-235b-a22b-2507"]
TOLS, SEEDS = [0.01, 0.02, 0.05], [0, 1, 2]
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--compact", default="data/llmrouterbench_compact.jsonl")
a = ap.parse_args()
if os.path.exists(a.out):
    sys.exit("exists")
t0 = time.time()
need = set(CHEAP) | set(EXPENSIVE)
tab = collections.defaultdict(dict)
for line in open(a.compact, encoding="utf8"):
    r = json.loads(line)
    if r["model"] in need and r["score"] is not None and not r["dataset"].startswith("arenahard"):
        tab[r["model"]][(r["dataset"], r["split"], r["index"])] = (float(r["score"]), float(r["cost"] or 0), float(r["ptok"] or 0), float(r["ctok"] or 0))


def make_pair(c, e):
    keys = sorted(set(tab[c]) & set(tab[e]))
    A = np.array([tab[c][k] + tab[e][k] for k in keys])
    tasks = np.array([f"{k[0]}/{k[1]}" for k in keys])
    return PairData(keys, tasks, A[:, 0], A[:, 4], A[:, 1], A[:, 5], A[:, 2], A[:, 3], np.zeros((len(keys), 1)))


def honest(d, E):
    n = len(d)
    allidx = np.arange(n)
    out = {t: [] for t in TOLS}
    for seed in SEEDS:
        fold = np.zeros(n, int)
        for t in np.unique(d.tasks):
            ii = np.where(d.tasks == t)[0]
            if len(ii) < 5:
                fold[ii] = np.arange(len(ii)) % 5
                continue
            for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(ii)):
                fold[ii[te]] = f
        dec = {t: np.zeros(n, bool) for t in TOLS}
        for f in range(5):
            te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
            s_te = direct_scores(d, E, tr, te)
            s_tr = np.zeros(len(tr))
            for itr, ite in KFold(4, shuffle=True, random_state=seed + 100).split(tr):
                s_tr[ite] = direct_scores(d, E, tr[itr], tr[ite])
            for tol in TOLS:
                # direct router: expensive only above tau, cheap only otherwise (cost of one model); calibrate on that policy
                cand = []
                for tt in np.concatenate([[-np.inf], np.unique(np.quantile(s_tr, np.linspace(0, 1, 201))), [np.inf]]):
                    acc, cost = direct_outcome(d, s_tr > tt, tr)
                    cand.append((acc, cost, tt))
                acc_ref = d.s_exp[tr].mean()
                best = min([c for c in cand if c[0] >= acc_ref - tol], key=lambda c: c[1])
                dec[tol][te] = s_te > best[2]
        for tol in TOLS:
            acc, cost = direct_outcome(d, dec[tol], allidx)
            out[tol].append(((d.s_exp.mean() - acc) * 100, 1 - cost / d.c_exp.sum()))
    return {t: (float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v]))) for t, v in out.items()}


L = [f"# X27: dataset-only cost-aware direct router over many pairs of LLMRouterBench (3 fold seeds; direct_scores with zero embeddings: task one-hot + prompt length); run {time.strftime('%Y-%m-%d %H:%M')}", "",
     "| cheap | expensive | queries | datasets | cheap acc | expensive acc | cheap cost / expensive cost | 1 pt: loss / saving | 2 pts | 5 pts |", "|---|---|---|---|---|---|---|---|---|---|"]
sav5 = []
for e in EXPENSIVE:
    for c in CHEAP:
        d = make_pair(c, e)
        E = np.zeros((len(d), 32))
        r = honest(d, E)
        ratio = d.c_cheap.sum() / d.c_exp.sum()
        L.append(f"| {c} | {e} | {len(d)} | {len(set(d.tasks))} | {d.s_cheap.mean():.3f} | {d.s_exp.mean():.3f} | {ratio:.1%} | " + " | ".join(f"{r[t][0]:+.2f} / {r[t][1]:+.1%}" for t in TOLS) + " |")
        sav5.append(r[0.05][1])
        print(c, e, "done", flush=True)
L.append(f"\nSaving at 5 points over the {len(sav5)} pairs: median {np.median(sav5):.1%}, min {min(sav5):.1%}, max {max(sav5):.1%}.")
L.append(f"elapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
