"""Check how queries can be aligned across models in LLMRouterBench (compact table).

For every (dataset, split):
  - rows per model, distinct `index` values per model, distinct query hashes per model
  - whether (index -> qhash) is the same mapping for every model (cross-model agreement)
  - how many indexes are duplicated inside one model file
Decision rule (fixed in advance): the alignment key is (dataset, split, index) when, for all models, index is unique inside
the file AND maps to the same qhash in >= 99% of shared indexes; otherwise the dataset is flagged and excluded from the
router experiments (not silently repaired).
Usage: python -I experiments/lrb_align_check.py [--out runs_lrb/align_check.md]
"""
import argparse
import collections
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "llmrouterbench_compact.jsonl")

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=None)
a = ap.parse_args()

rows = collections.defaultdict(lambda: collections.defaultdict(list))   # (ds, split) -> model -> [(index, qhash)]
for line in open(SRC, encoding="utf8"):
    r = json.loads(line)
    if r["model"] == "openrouter":
        continue
    rows[(r["dataset"], r["split"])][r["model"]].append((r["index"], r["qhash"]))

out = ["| dataset/split | models | rows/model (median) | idx unique per model | qhash unique per model | cross-model idx->qhash agreement | verdict |",
       "|---|---|---|---|---|---|---|"]
verdict_by = {}
for key, models in sorted(rows.items()):
    n_rows = sorted(len(v) for v in models.values())
    idx_unique = all(len({i for i, _ in v}) == len(v) for v in models.values())
    q_unique = all(len({q for _, q in v}) == len(v) for v in models.values())
    maps = {m: dict(v) for m, v in models.items()}
    agree = tot = 0
    all_idx = collections.Counter(i for v in maps.values() for i in v)
    for i, c in all_idx.items():
        if c < 2:
            continue
        hs = collections.Counter(v[i] for v in maps.values() if i in v)
        agree += hs.most_common(1)[0][1]
        tot += c
    ag = agree / tot if tot else float("nan")
    ok = idx_unique and ag >= 0.99
    verdict_by[key] = ok
    out.append(f"| {key[0]}/{key[1]} | {len(models)} | {n_rows[len(n_rows) // 2]} | {idx_unique} | {q_unique} | {ag:.4f} | {'OK (align by index)' if ok else 'FLAG'} |")
text = "\n".join(out)
print(text)
print("\nOK:", sum(verdict_by.values()), "FLAGGED:", sum(not v for v in verdict_by.values()))
if a.out:
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "x", encoding="utf8").write(text)
