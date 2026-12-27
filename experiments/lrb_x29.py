"""X29: free-signal cascade (task + lengths, ranking C) over 20 cheap / expensive pairs of LLMRouterBench. See CARDS.md card X29.
Usage (course-project folder): python experiments/lrb_x29.py --out runs/lrb/x29_<TS>.md
"""
import argparse
import os
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

sys.argv_backup = sys.argv
from routerkit.evaluate_ranked import honest_eval_ranked

# reuse the loader of X27 without running it: copy of make_pair
import collections
import json

from routerkit.data import PairData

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


L = [f"# X29: free-signal cascade (task + prompt length + cheap completion length; ranking C) over 20 pairs, 3 fold seeds; run {time.strftime('%Y-%m-%d %H:%M')}", "",
     "| cheap | expensive | cheap cost / expensive cost | 1 pt: loss / saving | 2 pts | 5 pts |", "|---|---|---|---|---|---|"]
sav5 = []
for e in EXPENSIVE:
    for c in CHEAP:
        d = make_pair(c, e)
        res = honest_eval_ranked(d, TOLS, SEEDS)
        ratio = d.c_cheap.sum() / d.c_exp.sum()
        cells = []
        for t in TOLS:
            sv = np.mean(res[("C", t)]["saving"]); sh = np.mean(res[("C", t)]["shortfall_points"])
            cells.append(f"{sh:+.2f} / {sv:+.1%}")
        L.append(f"| {c} | {e} | {ratio:.1%} | " + " | ".join(cells) + " |")
        sav5.append(np.mean(res[("C", 0.05)]["saving"]))
        print(c, e, "done", flush=True)
L.append(f"\nSaving at 5 points over the {len(sav5)} pairs: median {np.median(sav5):.1%}, min {min(sav5):.1%}, max {max(sav5):.1%}.")
L.append(f"elapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
