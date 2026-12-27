"""Proper upper bound for cheap-first cascades (replaces the two-point 'oracle cascade' row of lrb_cascade*.py).

A perfect-knowledge cascade pays the cheap answer for every query and escalates only queries where the cheap answer is wrong AND
the expensive answer is right (escalating anything else adds cost and no accuracy). Given an accuracy target
(always-expensive accuracy - tol) it escalates the cheapest such queries first until the target is reached.
cost = sum(cheap cost) + sum(expensive cost of escalated queries); saving = 1 - cost / sum(expensive cost over all queries).
A negative saving means even the perfect cascade is more expensive than always calling the expensive model.
Pairs: Qwen3-8B (cheap) with each expensive model; same non-judge datasets and complete cases as the cascade scripts.
Usage: python experiments/lrb_oracle_bound.py --out runs/lrb/oracle_bound_<TS>.md
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMPACT = os.path.join(ROOT, "data", "llmrouterbench_compact.jsonl")
CHEAP = "Qwen3-8B"
EXPENSIVE = ["gpt-5", "gemini-2.5-flash", "deepseek-v3-0324", "gpt-5-chat"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit("exists")
    tab = collections.defaultdict(dict)
    want = set([CHEAP] + EXPENSIVE)
    for line in open(COMPACT, encoding="utf8"):
        r = json.loads(line)
        if r["model"] in want and r["score"] is not None and not r["dataset"].startswith("arenahard"):
            tab[(r["dataset"], r["split"], r["model"])][r["index"]] = (float(r["score"]), float(r["cost"] or 0.0))
    out = ["# Upper bound for cheap-first cascades (perfect knowledge, partial escalation)\n",
           "| expensive | n | acc cheap | acc expensive | cost/q cheap | cost/q expensive | max possible acc | saving within 1pt | saving within 2pt | saving within 5pt |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for e in EXPENSIVE:
        rows = []
        for (d, s, m), v in tab.items():
            if m != CHEAP or (d, s, e) not in tab:
                continue
            for i in set(v) & set(tab[(d, s, e)]):
                rows.append(v[i] + tab[(d, s, e)][i])
        A = np.array(rows)
        Sc, Cc, Se, Ce = A[:, 0], A[:, 1], A[:, 2], A[:, 3]
        n = len(A)
        acc_e, cost_e = Se.mean(), Ce.sum()
        sav = []
        for tol in (0.01, 0.02, 0.05):
            target = acc_e - tol
            acc = Sc.mean()
            cost = Cc.sum()
            if acc < target:
                cand = np.where((Sc < 0.5) & (Se >= 0.5))[0]
                cand = cand[np.argsort(Ce[cand])]
                gain = (Se[cand] - Sc[cand]) / n
                cum = np.cumsum(gain)
                need = np.searchsorted(cum, target - acc) + 1
                if need > len(cand):
                    sav.append(float("nan"))
                    continue
                cost += Ce[cand[:need]].sum()
            sav.append(1 - cost / cost_e)
        out.append(f"| {e} | {n} | {Sc.mean():.4f} | {acc_e:.4f} | {Cc.mean():.6f} | {Ce.mean():.6f} | {np.maximum(Sc, Se).mean():.4f} | "
                   + " | ".join(f"{x:+.1%}" for x in sav) + " |")
    text = "\n".join(out)
    print(text)
    open(a.out, "x", encoding="utf8").write(text)


if __name__ == "__main__":
    main()
