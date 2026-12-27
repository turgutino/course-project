"""Convert the 700 LLMRouterBench result files into one compact table (no raw outputs).

Input : data/llmrouterbench/bench-release/<dataset>/<split>/<model>/*.json   (extracted, hash-verified archive)
Output: data/llmrouterbench_compact.jsonl  (new file, refuses to overwrite)
One row per (dataset, split, model, record): dataset, split, model, index, qhash, score, ptok, ctok, cost.
qhash = sha1 of origin_query, so queries can be aligned across models without trusting `index`.
Also writes <out>.files.json with the per-file header (performance, counts, fingerprint) for cross-checks.
Run: python -I experiments/lrb_compact.py
"""
import glob
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "llmrouterbench", "bench-release")
OUT = os.path.join(ROOT, "data", "llmrouterbench_compact.jsonl")

if os.path.exists(OUT):
    sys.exit(f"{OUT} exists; not overwriting")
files = sorted(glob.glob(os.path.join(SRC, "**", "*.json"), recursive=True))
print("files:", len(files), flush=True)
headers, n_rows, bad = [], 0, []
with open(OUT, "x", encoding="utf8") as fo:
    for i, f in enumerate(files):
        try:
            d = json.load(open(f, encoding="utf8"))
            recs = d["records"]
        except Exception as e:
            bad.append((f, f"{type(e).__name__}: {e}"[:150]))
            continue
        rel = os.path.relpath(f, SRC).replace("\\", "/")
        headers.append(dict(file=rel, model=d.get("model_name"), dataset=d.get("dataset_name"), split=d.get("split"),
                            performance=d.get("performance"), counts=d.get("counts"), n_records=len(recs),
                            fingerprint=d.get("data_fingerprint"), demo=d.get("demo")))
        for r in recs:
            q = r.get("origin_query") or r.get("prompt") or ""
            fo.write(json.dumps(dict(dataset=d.get("dataset_name"), split=d.get("split"), model=d.get("model_name"),
                                     index=r.get("index"), qhash=hashlib.sha1(q.encode("utf8")).hexdigest()[:16],
                                     score=r.get("score"), ptok=r.get("prompt_tokens"),
                                     ctok=r.get("completion_tokens"), cost=r.get("cost"))) + "\n")
            n_rows += 1
        if (i + 1) % 50 == 0:
            print(i + 1, "/", len(files), "rows", n_rows, flush=True)
json.dump(dict(headers=headers, unreadable=bad), open(OUT + ".files.json", "x", encoding="utf8"))
print("done rows", n_rows, "unreadable", len(bad), bad[:3])
