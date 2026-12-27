"""E0 runner for both decision models on the 231 public JevBench tasks. Supersedes e0_decider_calibration.py.

Models:
  strands   Strands Decider 2B (pip package strands-decider; checkpoint from HF through the mirror)
  startlux  StartLux-Decision-v1-2B (local folder with its own `startlux_decision` package)

Output: one jsonl row per task (same schema for both models, read by e0_analyze.py). Resumable and append-only:
rerunning skips ids already in the output file and never overwrites it.

Examples (project root, venv active, env.sh sourced):
  python experiments/e0_run.py --model startlux --variant orig --limit 5 --out runs/e0/startlux_pilot.jsonl
  python experiments/e0_run.py --model startlux --variant orig --out runs/e0/startlux_orig.jsonl
  python experiments/e0_run.py --model startlux --variant rev  --out runs/e0/startlux_rev.jsonl
Variants: orig = all tasks; rev = choice tasks only, option order reversed (option-order bias check).
Env: JEVBENCH_DIR, STRANDS_CKPT, STARTLUX_DIR.
"""
import argparse
import glob
import json
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JEV = os.environ.get("JEVBENCH_DIR", os.path.join(ROOT, "external", "jevbench"))
DATA = os.path.join(JEV, "datasets", "public", "*.jsonl")
STRANDS_CKPT = os.environ.get("STRANDS_CKPT", "StrandsAgents/strands-decider-2B-qwen3.5-v1-2610")
STARTLUX_DIR = os.environ.get("STARTLUX_DIR", "/root/autodl-tmp/huggingface/StartLux-Decision-2B")


def load_tasks():
    rows = []
    for f in sorted(glob.glob(DATA)):
        for line in open(f, encoding="utf8"):
            r = json.loads(line)
            r["subset"] = os.path.basename(f)[:-6]
            rows.append(r)
    return rows


def question_dict(q, variant):
    """Plain dict in the TypeSafe /v1/systemone format (same as the JevBench files)."""
    out = {"type": q["type"], "instructions": q["instructions"]}
    crit = q.get("criteria")
    if q["type"] == "choice" and variant == "rev":
        crit = dict(reversed(list(crit.items())))
    if crit is not None:
        out["criteria"] = crit
    return out


class StrandsRunner:
    def __init__(self):
        import torch
        from strands_decider.infer import load_engine
        self.engine = load_engine(STRANDS_CKPT, device="cuda" if torch.cuda.is_available() else "cpu")

    def ask(self, state, q):
        from strands_decider.schema import ChoiceQuestion, NoulQuestion, ScoreQuestion
        cls = {"noul": NoulQuestion, "choice": ChoiceQuestion, "score": ScoreQuestion}[q["type"]]
        resp = self.engine.ask(state, {"q": cls(**q)})
        a = resp.answers["q"]
        if q["type"] == "noul":
            return {"noul": float(a.noul)}, None, resp.usage.input_tokens
        return {"probabilities": {str(k): float(v) for k, v in a.probabilities.items()}}, float(a.confidence), \
            resp.usage.input_tokens


class StartLuxRunner:
    def __init__(self):
        sys.path.insert(0, STARTLUX_DIR)          # read-only use of the shared model folder
        from startlux_decision import StartLuxDecision
        self.m = StartLuxDecision(STARTLUX_DIR, images=False)

    def ask(self, state, q):
        answers, usage = self.m.decide(state, {"q": q})
        a = answers["q"]
        if q["type"] == "noul":
            return {"noul": float(a["noul"])}, None, usage["input_tokens"]
        return {"probabilities": {str(k): float(v) for k, v in a["probabilities"].items()}}, \
            float(a["confidence"]), usage["input_tokens"]


def run(model, variant, limit, out):
    runner = StrandsRunner() if model == "strands" else StartLuxRunner()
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
                ans, conf_repo, ntok = runner.ask(t["state"], question_dict(t["question"], variant))
            except Exception as e:
                traceback.print_exc()
                fo.write(json.dumps(dict(id=t["id"], subset=t["subset"], type=typ, family=t["family"],
                                         model=model, variant=variant,
                                         error=f"{type(e).__name__}: {str(e)[:200]}")) + "\n")
                fo.flush()
                continue
            probs = {"yes": ans["noul"], "no": 1.0 - ans["noul"]} if typ == "noul" else ans["probabilities"]
            pred = max(probs, key=probs.get)
            row = dict(id=t["id"], subset=t["subset"], type=typ, family=t["family"], model=model, variant=variant,
                       expected=str(t["expected"]), pred=str(pred), probs=probs, pmax=max(probs.values()),
                       conf_repo=conf_repo, correct=int(str(pred) == str(t["expected"])), in_tokens=ntok,
                       sec=round(time.time() - t0, 3))
            fo.write(json.dumps(row) + "\n")
            fo.flush()
            print(i, t["id"], row["correct"], round(row["pmax"], 3), row["sec"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["strands", "startlux"], required=True)
    ap.add_argument("--variant", choices=["orig", "rev"], default="orig")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a.model, a.variant, a.limit, a.out)
