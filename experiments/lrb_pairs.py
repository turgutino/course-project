"""Realistic routing headroom on LLMRouterBench: ONE cheap model vs ONE expensive model.

For each dataset where both models answered the same queries:
  acc_cheap, acc_exp   : mean score of each model
  acc_oracle           : mean of max(score_cheap, score_exp)  (ideal router quality)
  ideal_cost           : cost if an ideal router uses the cheap answer whenever it is correct, else pays for BOTH
                         (cheap is tried first, then escalation), compared with cost_exp (always expensive)
  save_at_equal_acc    : 1 - ideal_cost / cost_exp, only meaningful when acc_oracle >= acc_exp
Pairs (fixed before looking): Qwen3-8B (cheap) with gpt-5, gemini-2.5-flash, deepseek-v3-0324 (expensive).
Cost = the dataset's own `cost` field (provider prices from the benchmark authors); cheap-model cost is a hosted price, not our GPU cost.
Usage: python -I experiments/lrb_pairs.py
"""
import collections
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "llmrouterbench_compact.jsonl")
CHEAP = "Qwen3-8B"
EXPENSIVE = ["gpt-5", "gemini-2.5-flash", "deepseek-v3-0324"]

tab = collections.defaultdict(lambda: collections.defaultdict(dict))
for line in open(SRC, encoding="utf8"):
    r = json.loads(line)
    if r["model"] not in [CHEAP] + EXPENSIVE or r["score"] is None:
        continue
    m = tab[(r["dataset"], r["split"])][r["model"]]
    if r["qhash"] not in m:
        m[r["qhash"]] = (float(r["score"]), float(r["cost"] or 0))

print("| dataset/split | expensive | n | acc cheap | acc exp | acc oracle | oracle-exp | cost exp | ideal cost | saving |")
print("|---|---|---|---|---|---|---|---|---|---|")
agg = collections.defaultdict(list)
for (ds, sp), models in sorted(tab.items()):
    if CHEAP not in models:
        continue
    for e in EXPENSIVE:
        if e not in models:
            continue
        qs = sorted(set(models[CHEAP]) & set(models[e]))
        if len(qs) < 30:
            continue
        n = len(qs)
        ac = sum(models[CHEAP][q][0] for q in qs) / n
        ae = sum(models[e][q][0] for q in qs) / n
        ao = sum(max(models[CHEAP][q][0], models[e][q][0]) for q in qs) / n
        ce = sum(models[e][q][1] for q in qs)
        ci = sum(models[CHEAP][q][1] + (0 if models[CHEAP][q][0] >= 1 else models[e][q][1]) for q in qs)
        sav = 1 - ci / ce if ce else float("nan")
        print(f"| {ds}/{sp} | {e} | {n} | {ac:.3f} | {ae:.3f} | {ao:.3f} | {ao - ae:+.3f} | {ce:.3f} | {ci:.3f} | {sav:+.1%} |")
        agg[e].append((n, ao - ae, sav))
print()
for e, v in agg.items():
    w = sum(x[0] for x in v)
    print(f"{e}: {len(v)} datasets; query-weighted mean (oracle - expensive) {sum(x[0]*x[1] for x in v)/w:+.3f}; "
          f"query-weighted mean ideal cost saving {sum(x[0]*x[2] for x in v)/w:+.1%}")
