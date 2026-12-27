"""E0: run Strands Decider 2B on the 231 public JevBench tasks and cache every output.

Output: one jsonl row per task (probabilities, prediction, correctness, repo confidence, latency).
Resumable: rerunning skips ids already in the output file.

Variants:
  orig  all 231 tasks as written.
  rev   only `choice` tasks, with the option order reversed (tests option-order bias).

Usage (from the project root):
  python experiments/e0_decider_calibration.py --variant orig --limit 5 --out runs/e0/pilot_orig.jsonl
  python experiments/e0_decider_calibration.py --variant orig --out runs/e0/orig.jsonl
  python experiments/e0_decider_calibration.py --variant rev  --out runs/e0/rev.jsonl
Environment: JEVBENCH_DIR (default external/jevbench), E0_CKPT (default HF repo id or local path).
"""
import argparse
import glob
import json
import os
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JEV = os.environ.get("JEVBENCH_DIR", os.path.join(ROOT, "external", "jevbench"))
DATA = os.path.join(JEV, "datasets", "public", "*.jsonl")
CKPT = os.environ.get("E0_CKPT", "StrandsAgents/strands-decider-2B-qwen3.5-v1-2610")


def load_tasks():
    rows = []
    for f in sorted(glob.glob(DATA)):
        for line in open(f, encoding="utf8"):
            r = json.loads(line)
            r["subset"] = os.path.basename(f)[:-6]
            rows.append(r)
    return rows


def to_question(q, variant="orig"):
    from strands_decider.schema import ChoiceQuestion, NoulQuestion, ScoreQuestion
    if q["type"] == "noul":
        return NoulQuestion(instructions=q["instructions"], criteria=q.get("criteria"))
    if q["type"] == "choice":
        crit = q["criteria"]
        if variant == "rev":
            crit = dict(reversed(list(crit.items())))
        return ChoiceQuestion(instructions=q["instructions"], criteria=crit)
    return ScoreQuestion(instructions=q["instructions"], criteria=q["criteria"])


def run(variant, limit, out):
    import torch
    from strands_decider.infer import load_engine
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, "checkpoint:", CKPT, flush=True)
    engine = load_engine(CKPT, device=dev)
    tasks = load_tasks()
    if variant == "rev":
        tasks = [t for t in tasks if t["question"]["type"] == "choice"]
    if limit:
        tasks = tasks[:limit]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["id"] for l in open(out, encoding="utf8")}
    with open(out, "a", encoding="utf8") as fo:
        for i, t in enumerate(tasks):
            if t["id"] in done:
                continue
            typ = t["question"]["type"]
            t0 = time.time()
            try:
                resp = engine.ask(t["state"], {"q": to_question(t["question"], variant)})
                a = resp.answers["q"]
            except Exception as e:  # keep going, log the failure as a row
                traceback.print_exc()
                row = dict(id=t["id"], subset=t["subset"], type=typ, family=t["family"],
                           variant=variant, error=f"{type(e).__name__}: {str(e)[:200]}")
                fo.write(json.dumps(row) + "\n")
                fo.flush()
                continue
            if typ == "noul":
                probs = {"yes": float(a.noul), "no": 1.0 - float(a.noul)}
                conf_repo = None
            else:
                probs = {str(k): float(v) for k, v in a.probabilities.items()}
                conf_repo = float(a.confidence)
            pred = max(probs, key=probs.get)
            row = dict(id=t["id"], subset=t["subset"], type=typ, family=t["family"],
                       variant=variant, expected=str(t["expected"]), pred=str(pred),
                       probs=probs, pmax=max(probs.values()), conf_repo=conf_repo,
                       correct=int(str(pred) == str(t["expected"])),
                       in_tokens=resp.usage.input_tokens, sec=round(time.time() - t0, 3))
            fo.write(json.dumps(row) + "\n")
            fo.flush()
            print(i, t["id"], row["correct"], round(row["pmax"], 3), row["sec"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["orig", "rev"], default="orig")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a.variant, a.limit, a.out)
