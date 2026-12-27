"""Extract prompt + raw output + score of ONE model for chosen dataset/splits from the extracted LLMRouterBench files.

Used to teacher-force the cheap model's own outputs on the server (token probabilities are not part of the benchmark).
Output (new file, refuses to overwrite): data/lrb_<model>_outputs.jsonl with dataset, split, index, prompt, raw_output, score,
prompt_tokens, completion_tokens, cost.
Usage: python -I experiments/lrb_extract_outputs.py --model Qwen3-8B
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "llmrouterbench", "bench-release")
SETS = [("aime", "hybrid"), ("gpqa", "test"), ("livecodebench", "test"), ("livemathbench", "test"), ("mmlupro", "test_1000")]

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
a = ap.parse_args()
out = os.path.join(ROOT, "data", f"lrb_{a.model.replace('/', '_')}_outputs.jsonl")
if os.path.exists(out):
    sys.exit("exists; not overwriting")
n = 0
with open(out, "x", encoding="utf8") as fo:
    for ds, sp in SETS:
        files = glob.glob(os.path.join(SRC, ds, sp, a.model, "*.json"))
        if len(files) != 1:
            print("WARNING", ds, sp, "files:", len(files))
            continue
        for r in json.load(open(files[0], encoding="utf8"))["records"]:
            fo.write(json.dumps(dict(dataset=ds, split=sp, index=r["index"], prompt=r.get("prompt"), raw_output=r.get("raw_output"),
                                     score=r.get("score"), prompt_tokens=r.get("prompt_tokens"),
                                     completion_tokens=r.get("completion_tokens"), cost=r.get("cost")), ensure_ascii=False) + "\n")
            n += 1
        print(ds, sp, "done", flush=True)
print("rows", n, "->", out)
