"""Extract query texts (prompt and origin_query, truncated) per (dataset, split, index) from ONE model file per dataset.

Alignment across models is by `index` (verified: runs_lrb/align_check_20261022.md). A second model file per dataset is used
to confirm that the text is identical (sha1 of origin_query), and mismatches are counted.
Output: data/llmrouterbench_queries.jsonl (new file, refuses to overwrite): dataset, split, index, origin_query, prompt.
Run: python -I experiments/lrb_queries.py
"""
import glob
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "llmrouterbench", "bench-release")
OUT = os.path.join(ROOT, "data", "llmrouterbench_queries.jsonl")
MAXC = 4000
if os.path.exists(OUT):
    sys.exit("exists; not overwriting")

groups = {}
for f in sorted(glob.glob(os.path.join(SRC, "**", "*.json"), recursive=True)):
    rel = os.path.relpath(f, SRC).replace("\\", "/").split("/")
    ds, split, model = rel[0], rel[1], rel[2]
    if model == "openrouter":
        continue
    groups.setdefault((ds, split), []).append(f)

n_rows = n_mis = n_chk = 0
with open(OUT, "x", encoding="utf8") as fo:
    for (ds, split), files in sorted(groups.items()):
        main = json.load(open(files[0], encoding="utf8"))["records"]
        texts = {}
        for r in main:
            texts[r["index"]] = r
            fo.write(json.dumps(dict(dataset=ds, split=split, index=r["index"],
                                     origin_query=(r.get("origin_query") or "")[:MAXC],
                                     prompt=(r.get("prompt") or "")[:MAXC]), ensure_ascii=False) + "\n")
            n_rows += 1
        if len(files) > 1:
            other = json.load(open(files[-1], encoding="utf8"))["records"]
            for r in other:
                a = texts.get(r["index"])
                if a is None:
                    n_mis += 1
                    continue
                n_chk += 1
                if hashlib.sha1((a.get("origin_query") or "").encode()).hexdigest() != hashlib.sha1((r.get("origin_query") or "").encode()).hexdigest():
                    n_mis += 1
        print(ds, split, len(main), "files", len(files), flush=True)
print("rows", n_rows, "cross-checked", n_chk, "mismatches", n_mis)
