"""X26: task-type lookup versus best single model versus oracle on RouterEval's leaderboard correctness matrices. See CARDS.md card X26.
Usage (course-project folder): python -I experiments/routereval_x26.py --pkl data/routereval_20261101/extracted/leaderboard_score/leaderboard_new.pkl --out runs/lrb/x26_<TS>.md
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import inspect_pickle as ip

ap = argparse.ArgumentParser()
ap.add_argument("--pkl", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", type=int, default=20)
ap.add_argument("--pools", type=int, default=200)
a = ap.parse_args()
if os.path.exists(a.out):
    sys.exit("exists")
t0 = time.time()
obj = ip.Safe(open(a.pkl, "rb")).load()
data = {k: np.asarray(v["correctness"], float) for k, v in obj["data"].items()}
models = np.asarray(obj["model"])
M = len(models)
ok = np.ones(M, bool)
for k, v in data.items():
    ok &= ~np.isnan(v).any(0)
print("models with complete data:", int(ok.sum()), "of", M, flush=True)
idx_ok = np.where(ok)[0]
fam = lambda name: name.split("_")[0]
FAMS = sorted({fam(k) for k in data})
sub_names = sorted(data)
allq = np.concatenate([data[k][:, idx_ok] for k in sub_names], 0)
overall = allq.mean(0)
top300 = idx_ok[np.argsort(-overall)[:300]]
rng = np.random.default_rng(0)
cols = {k: i for i, k in enumerate(sub_names)}


def run(pool_source, K):
    res = {"best single": [], "lookup per family": [], "lookup per sub-benchmark": [], "oracle": [], "closure family": [], "closure sub": []}
    for s in range(a.seeds):
        r = np.random.default_rng(1000 + s)
        split = {k: r.random(len(v)) < 0.5 for k, v in data.items()}       # True = train
        for _ in range(a.pools // 10):
            pool = r.choice(pool_source, size=K, replace=False)
            tr = {k: data[k][split[k]][:, pool] for k in data}
            te = {k: data[k][~split[k]][:, pool] for k in data}
            n_te = sum(len(v) for v in te.values())
            tr_all = np.concatenate(list(tr.values()), 0)
            best = int(np.argmax(tr_all.mean(0)))
            acc_best = sum(v[:, best].sum() for v in te.values()) / n_te
            acc_sub = 0.0
            for k in data:
                acc_sub += te[k][:, int(np.argmax(tr[k].mean(0)))].sum()
            acc_sub /= n_te
            acc_fam = 0.0
            for f in FAMS:
                ks = [k for k in data if fam(k) == f]
                trf = np.concatenate([tr[k] for k in ks], 0)
                b = int(np.argmax(trf.mean(0)))
                acc_fam += sum(te[k][:, b].sum() for k in ks)
            acc_fam /= n_te
            acc_or = sum(v.max(1).sum() for v in te.values()) / n_te
            res["best single"].append(acc_best)
            res["lookup per family"].append(acc_fam)
            res["lookup per sub-benchmark"].append(acc_sub)
            res["oracle"].append(acc_or)
            gap = acc_or - acc_best
            if gap > 1e-9:
                res["closure family"].append((acc_fam - acc_best) / gap)
                res["closure sub"].append((acc_sub - acc_best) / gap)
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in res.items()}


L = [f"# X26: task-type lookup on RouterEval leaderboard correctness ({len(sub_names)} sub-benchmarks, {int(ok.sum())} models with complete data, {sum(len(v) for v in data.values())} queries); run {time.strftime('%Y-%m-%d %H:%M')}", "",
     f"{a.seeds} random 50/50 splits per sub-benchmark x {a.pools // 10} random pools per split; test accuracy; closure = (lookup - best single) / (oracle - best single). Families: {', '.join(FAMS)}.", "",
     "| pool source | K | best single | lookup per family | lookup per sub-benchmark | oracle | gap closure, family | gap closure, sub-benchmark |", "|---|---|---|---|---|---|---|---|"]
for name, src in (("all models", idx_ok), ("top 300 models", top300)):
    for K in (3, 5, 10, 20):
        r = run(src, K)
        L.append(f"| {name} | {K} | {r['best single'][0]:.3f} | {r['lookup per family'][0]:.3f} | {r['lookup per sub-benchmark'][0]:.3f} | {r['oracle'][0]:.3f} | {r['closure family'][0]:.1%} +- {r['closure family'][1]:.1%} | {r['closure sub'][0]:.1%} +- {r['closure sub'][1]:.1%} |")
        print(name, K, "done", flush=True)
L.append(f"\nelapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
