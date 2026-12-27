"""X31: price of the guarantee across 10 cheap / expensive pairs (free-signal ranking C). See CARDS.md card X31.
Usage (course-project folder): python experiments/lrb_x31.py --out runs/lrb/x31_<TS>.md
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

from routerkit.bounds_plugin import betting_ucb_plugin
from routerkit.calibrate import choose_threshold
from routerkit.data import PairData
from routerkit.guarantee_fs3 import choose_valid_shuffled
from routerkit.ranking import rank_scores

CHEAP = ["Qwen3-8B", "DeepSeek-R1-0528-Qwen3-8B", "NVIDIA-Nemotron-Nano-9B-v2", "Intern-S1-mini", "DeepSeek-R1-Distill-Qwen-7B"]
EXPENSIVE = ["gpt-5", "gemini-2.5-pro"]
TOLS, SEEDS = [0.01, 0.02, 0.05], [0, 1]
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


def pooled(d, esc):
    acc = np.where(esc >= 1, d.s_exp, d.s_cheap).mean()
    cost = np.where(esc == 2, d.c_exp, d.c_cheap + np.where(esc == 1, d.c_exp, 0)).sum()
    return (d.s_exp.mean() - acc) * 100, 1 - cost / d.c_exp.sum()


L = [f"# X31: price of the guarantee across pairs (free-signal ranking C, delta 0.1, full calibration, seeds {SEEDS}); run {time.strftime('%Y-%m-%d %H:%M')}", "",
     "| cheap | expensive | cost ratio | target (pts) | plain: loss / saving / violations | guaranteed (plug-in, permuted): loss / saving / violations |", "|---|---|---|---|---|---|"]
for e in EXPENSIVE:
    for c in CHEAP:
        d = make_pair(c, e)
        n = len(d)
        ratio = d.c_cheap.sum() / d.c_exp.sum()
        res = {(t, k): [] for t in TOLS for k in ("plain", "guar")}
        for seed in SEEDS:
            fold = np.zeros(n, int)
            for task in np.unique(d.tasks):
                ii = np.where(d.tasks == task)[0]
                for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(ii)):
                    fold[ii[te]] = f
            store = []
            for f in range(5):
                te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
                s_te = rank_scores(d, tr, te)["C"]
                s_tr = np.zeros(len(tr))
                for itr, ite in KFold(4, shuffle=True, random_state=seed + 100).split(tr):
                    s_tr[ite] = rank_scores(d, tr[itr], tr[ite])["C"]
                store.append((te, tr, s_te, s_tr))
            for t in TOLS:
                for kind in ("plain", "guar"):
                    esc = np.zeros(n, int)
                    for te, tr, s_te, s_tr in store:
                        if kind == "plain":
                            th = choose_threshold(s_tr, d.s_cheap[tr], d.s_exp[tr], d.c_cheap[tr], d.c_exp[tr], tol=t, n_grid=301)
                        else:
                            th = choose_valid_shuffled(betting_ucb_plugin, s_tr, d.s_cheap[tr], d.s_exp[tr], d.c_cheap[tr], d.c_exp[tr], tol=t)
                        esc[te] = 2 if th.tau is None else (s_te > th.tau).astype(int)
                    res[(t, kind)].append(pooled(d, esc))
        for t in TOLS:
            cells = []
            for kind in ("plain", "guar"):
                v = np.array(res[(t, kind)])
                cells.append(f"{v[:, 0].mean():+.2f} / {v[:, 1].mean():+.1%} / {(v[:, 0] > t * 100).mean():.0%}")
            L.append(f"| {c} | {e} | {ratio:.1%} | {t * 100:.0f} | {cells[0]} | {cells[1]} |")
        print(c, e, "done", flush=True)
L.append(f"\nelapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
