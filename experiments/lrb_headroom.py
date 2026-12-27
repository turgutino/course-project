"""Routing headroom on LLMRouterBench (from the compact table): Best Single vs Oracle per dataset and pool.

Definitions (fixed before looking at results):
  pool 'light'    = the 20 lightweight 7-9B models of the paper's performance setting
  pool 'flagship' = every other model except the 'openrouter' router baseline
  Only queries answered by ALL models of the pool within a (dataset, split) are used (complete cases).
  Queries are aligned by sha1 of origin_query; duplicated queries inside one model file keep the first row.
  best_single = highest mean score of one model; oracle = mean over queries of the max score over models;
  gap = oracle - best_single; random = mean of all model means; unsolvable = share of queries where max score == 0;
  all_same = share of queries where every model has the same score (no routing decision matters).
Usage: python -I experiments/lrb_headroom.py [--out runs_lrb/headroom.md]
"""
import argparse
import collections
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "llmrouterbench_compact.jsonl")
LIGHT = {"DeepHermes-3-Llama-3-8B-Preview", "DeepSeek-R1-0528-Qwen3-8B", "DeepSeek-R1-Distill-Qwen-7B", "Fin-R1",
         "GLM-Z1-9B-0414", "Intern-S1-mini", "Llama-3.1-8B-Instruct", "Llama-3.1-8B-UltraMedical",
         "Llama-3.1-Nemotron-Nano-8B-v1", "MiMo-7B-RL-0530", "MiniCPM4.1-8B", "NVIDIA-Nemotron-Nano-9B-v2",
         "OpenThinker3-7B", "Qwen2.5-Coder-7B-Instruct", "Qwen3-8B", "cogito-v1-preview-llama-8B", "gemma-2-9b-it",
         "glm-4-9b-chat", "granite-3.3-8b-instruct", "internlm3-8b-instruct"}
ROUTERS = {"openrouter"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    # (dataset, split) -> model -> {qhash: (score, cost)}
    tab = collections.defaultdict(lambda: collections.defaultdict(dict))
    dup = collections.Counter()
    nonbin = collections.Counter()
    for line in open(SRC, encoding="utf8"):
        r = json.loads(line)
        if r["model"] in ROUTERS or r["score"] is None:
            continue
        m = tab[(r["dataset"], r["split"])][r["model"]]
        if r["qhash"] in m:
            dup[(r["dataset"], r["split"])] += 1
            continue
        m[r["qhash"]] = (float(r["score"]), float(r["cost"] or 0))
        if r["score"] not in (0, 1, 0.0, 1.0):
            nonbin[(r["dataset"], r["split"])] += 1

    rows = []
    for (ds, sp), models in sorted(tab.items()):
        for pool_name, pool in (("light", [m for m in models if m in LIGHT]),
                                ("flagship", [m for m in models if m not in LIGHT])):
            if len(pool) < 2:
                continue
            common = set.intersection(*[set(models[m]) for m in pool])
            if len(common) < 30:
                continue
            qs = sorted(common)
            means = {m: sum(models[m][q][0] for q in qs) / len(qs) for m in pool}
            best_m = max(means, key=means.get)
            best = means[best_m]
            oracle = sum(max(models[m][q][0] for m in pool) for q in qs) / len(qs)
            unsolv = sum(max(models[m][q][0] for m in pool) == 0 for q in qs) / len(qs)
            same = sum(len({models[m][q][0] for m in pool}) == 1 for q in qs) / len(qs)
            rows.append(dict(ds=ds, sp=sp, pool=pool_name, nm=len(pool), nq=len(qs), best=best, best_m=best_m,
                             oracle=oracle, gap=oracle - best, rnd=sum(means.values()) / len(means),
                             unsolv=unsolv, same=same, dup=dup[(ds, sp)], nonbin=nonbin[(ds, sp)]))
    out = ["| dataset/split | pool | models | queries | best single (model) | oracle | gap | random | unsolvable | all-same | dup | non-binary |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['ds']}/{r['sp']} | {r['pool']} | {r['nm']} | {r['nq']} | {r['best']:.3f} ({r['best_m']}) | "
                   f"{r['oracle']:.3f} | {r['gap']:+.3f} | {r['rnd']:.3f} | {r['unsolv']:.3f} | {r['same']:.3f} | "
                   f"{r['dup']} | {r['nonbin']} |")
    for pool in ("light", "flagship"):
        sel = [r for r in rows if r["pool"] == pool]
        if sel:
            w = sum(r["nq"] for r in sel)
            out.append(f"\n{pool}: {len(sel)} dataset/splits, {w} queries; query-weighted mean gap "
                       f"{sum(r['gap'] * r['nq'] for r in sel) / w:.3f}; unweighted mean gap {sum(r['gap'] for r in sel) / len(sel):.3f}")
    text = "\n".join(out)
    print(text)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out, "x", encoding="utf8").write(text)


if __name__ == "__main__":
    main()
