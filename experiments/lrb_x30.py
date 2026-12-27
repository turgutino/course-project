"""X30: cross-fitted AUROC of free signals for 'cheap model wrong' over 5 cheap models. See CARDS.md card X30.
Usage (course-project folder): python experiments/lrb_x30.py --out runs/lrb/x30_<TS>.md
"""
import argparse
import collections
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from routerkit.signals import zscore_by_task

CHEAP = ["Qwen3-8B", "DeepSeek-R1-0528-Qwen3-8B", "NVIDIA-Nemotron-Nano-9B-v2", "Intern-S1-mini", "DeepSeek-R1-Distill-Qwen-7B"]
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--compact", default="data/llmrouterbench_compact.jsonl")
a = ap.parse_args()
if os.path.exists(a.out):
    sys.exit("exists")
tab = collections.defaultdict(dict)
for line in open(a.compact, encoding="utf8"):
    r = json.loads(line)
    if (r["model"] in CHEAP or r["model"] == "gpt-5") and r["score"] is not None and not r["dataset"].startswith("arenahard"):
        tab[r["model"]][(r["dataset"], r["split"], r["index"])] = (float(r["score"]), float(r["ptok"] or 0), float(r["ctok"] or 0))
L = ["# X30: cross-fitted AUROC of free signals for 'cheap model wrong' (5 folds stratified by task, 3 seeds)", "",
     "| cheap model | queries | wrong rate | task prior | task + prompt + completion length | per dataset (length model): " + "|", "|---|---|---|---|---|---|"]
for c in CHEAP:
    keys = sorted(set(tab[c]) & set(tab["gpt-5"]))
    A = np.array([tab[c][k] for k in keys])
    tasks = np.array([f"{k[0]}/{k[1]}" for k in keys])
    wrong = (A[:, 0] < 0.5).astype(int)
    names = sorted(set(tasks))
    onehot = np.stack([(tasks == t).astype(float) for t in names], 1)
    length = np.stack([np.log1p(A[:, 2]), np.log1p(A[:, 1])], 1)
    res = {"prior": [], "length": []}
    per = collections.defaultdict(list)
    for seed in range(3):
        fold = np.zeros(len(keys), int)
        for t in names:
            ii = np.where(tasks == t)[0]
            for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(ii)):
                fold[ii[te]] = f
        oof = {"prior": np.zeros(len(keys)), "length": np.zeros(len(keys))}
        for f in range(5):
            te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
            for name, X in (("prior", onehot), ("length", np.hstack([onehot, zscore_by_task(length, tasks, tr)]))):
                oof[name][te] = LogisticRegression(max_iter=3000).fit(X[tr], wrong[tr]).predict_proba(X[te])[:, 1]
        for name in oof:
            res[name].append(roc_auc_score(wrong, oof[name]))
        for t in names:
            m = tasks == t
            per[t].append(roc_auc_score(wrong[m], oof["length"][m]) if 0 < wrong[m].sum() < m.sum() else float("nan"))
    L.append(f"| {c} | {len(keys)} | {wrong.mean():.1%} | {np.mean(res['prior']):.3f} | {np.mean(res['length']):.3f} | " + ", ".join(f"{t.split('/')[0]} {np.nanmean(v):.2f}" for t, v in per.items()) + " |")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
