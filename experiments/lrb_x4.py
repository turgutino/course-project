"""X4: three-tier cascade Qwen3-8B -> DeepSeek-R1-0528 -> gpt-5 with training-chosen thresholds (honest protocol). See CARDS.md card "X4 (revised)".

Usage (from the course-project folder, no python -I): python experiments/lrb_x4.py --config configs/lrb_gpt5.toml --out runs/lrb/x4_<TS>.md
"""
import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.model_selection import KFold

from routerkit.config import Config
from routerkit.data import PairData, load_lrb_pair
from routerkit.ranking import rank_scores

MID = "deepseek-r1-0528"
TOLS = [0.01, 0.02, 0.05]

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
if os.path.exists(a.out):
    sys.exit("exists")
t0 = time.time()
cfg = Config.load(a.config)
big = load_lrb_pair(cfg.compact, cfg.features, cfg.cheap, cfg.expensive)
mid = load_lrb_pair(cfg.compact, cfg.features, cfg.cheap, MID)
mid_row = {k: i for i, k in enumerate(mid.keys)}
keep = [i for i, k in enumerate(big.keys) if k in mid_row]
mid_idx = [mid_row[big.keys[i]] for i in keep]
fields = ("tasks", "s_cheap", "s_exp", "c_cheap", "c_exp", "prompt_tokens", "cheap_tokens", "feats")
d = PairData([big.keys[i] for i in keep], *[getattr(big, f)[keep] for f in fields])
s_mid, c_mid = mid.s_exp[mid_idx], mid.c_exp[mid_idx]
n = len(d)
assert np.allclose(mid.s_cheap[mid_idx], d.s_cheap)
Sc, Cc, Se, Ce = d.s_cheap, d.c_cheap, d.s_exp, d.c_exp
tasks = np.unique(d.tasks)


def stage2(esc_mask, idx):
    """per-task choice on the rows idx whose esc_mask is True: True = use the middle tier"""
    use_mid = {}
    for t in tasks:
        m = esc_mask & (d.tasks[idx] == t)
        use_mid[t] = bool(m.sum() > 0 and s_mid[idx][m].mean() >= Se[idx][m].mean())
    return use_mid


def policy(score, idx, tau, use_mid, variant):
    """returns accuracy and cost per query for the rows idx"""
    e = score > tau
    mid_mask = e & (np.array([use_mid.get(t, False) for t in d.tasks[idx]]) if variant == "three-tier" else (variant == "two-tier mid"))
    s = np.where(e, np.where(mid_mask, s_mid[idx], Se[idx]), Sc[idx])
    c = Cc[idx] + np.where(e, np.where(mid_mask, c_mid[idx], Ce[idx]), 0.0)
    return s, c


VARIANTS = ["two-tier gpt-5", "two-tier mid", "three-tier"]
cell = {(v, t): {"short": [], "save": []} for v in VARIANTS for t in TOLS}
for seed in cfg.seeds:
    fold = np.zeros(n, int)
    for t in tasks:
        ii = np.where(d.tasks == t)[0]
        for f, (_, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(ii)):
            fold[ii[te]] = f
    acc_pool = {(v, t): np.zeros(n) for v in VARIANTS for t in TOLS}
    cost_pool = {(v, t): np.zeros(n) for v in VARIANTS for t in TOLS}
    for f in range(5):
        te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
        s_te = rank_scores(d, tr, te)["C"]
        s_tr = np.zeros(len(tr))
        for itr, ite in KFold(4, shuffle=True, random_state=seed + 100).split(tr):
            s_tr[ite] = rank_scores(d, tr[itr], tr[ite])["C"]
        acc_ref = Se[tr].mean()
        taus = np.concatenate([[-np.inf], np.unique(np.quantile(s_tr, np.linspace(0, 1, 301))), [np.inf]])
        for v in VARIANTS:
            cand = []
            for tau in taus:
                um = stage2(s_tr > tau, tr) if v == "three-tier" else {}
                s, c = policy(s_tr, tr, tau, um, v)
                cand.append((s.mean(), c.mean(), tau, um))
            for tol in TOLS:
                ok = [x for x in cand if x[0] >= acc_ref - tol]
                best = min(ok, key=lambda x: x[1]) if ok else None
                if best is None or best[1] >= Ce[tr].mean():           # fallback: gpt-5 only
                    acc_pool[(v, tol)][te], cost_pool[(v, tol)][te] = Se[te], Ce[te]
                else:
                    s, c = policy(s_te, te, best[2], best[3], v)
                    acc_pool[(v, tol)][te], cost_pool[(v, tol)][te] = s, c
    for v in VARIANTS:
        for tol in TOLS:
            cell[(v, tol)]["short"].append((Se.mean() - acc_pool[(v, tol)].mean()) * 100)
            cell[(v, tol)]["save"].append(1 - cost_pool[(v, tol)].sum() / Ce.sum())
    print("seed", seed, "done", flush=True)

L = [f"# X4: three-tier cascade {cfg.cheap} -> {MID} -> {cfg.expensive} ({n} queries, seeds {cfg.seeds}); run {time.strftime('%Y-%m-%d %H:%M')}",
     f"Always-gpt-5 accuracy {Se.mean():.4f}, always-{MID} {s_mid.mean():.4f}, always-cheap {Sc.mean():.4f}. Saving = 1 - realised cost / always-gpt-5 cost. Stage-1 score = ranking C of the cheap -> gpt-5 pair.", "",
     "| policy | tol (pts) | realised shortfall (pts) | realised saving mean +- sd |", "|---|---|---|---|"]
for v in VARIANTS:
    for tol in TOLS:
        sh, sv = np.array(cell[(v, tol)]["short"]), np.array(cell[(v, tol)]["save"])
        L.append(f"| {v} | {tol * 100:.0f} | {sh.mean():+.2f} | {sv.mean():+.1%} +- {sv.std():.1%} |")
L.append(f"\nelapsed {time.time() - t0:.0f}s")
text = "\n".join(L)
print(text)
open(a.out, "x", encoding="utf8").write(text)
