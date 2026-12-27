"""X13 step 1: hidden-state features of a model re-reading its OWN recorded outputs (teacher-forced, one forward pass per record).

For decoder layers 9, 18, 27 and 'final' (last_hidden_state after the final norm) save the hidden state at the last output position
('last') and the mean over the last 256 output positions ('tail'), float16. Output: part files runs/lrb/<name>_parts/part_XXXXXX.npz
with keys: rec (record ids as 'dataset|split|index'), and arrays L9_last, L9_tail, L18_last, ..., Lfinal_tail (n x 4096).
Resumable (skips records already stored), create-only, refuses to start on a busy shared GPU.
Usage: python experiments/lrb_hidden.py --model models/Qwen3-8B --inp data/lrb_Qwen3-8B_outputs.jsonl --name hidden_qwen3-8b_<TS> [--limit N]
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYERS = [9, 18, 27]          # 1-indexed decoder layers; 'final' comes from last_hidden_state
PART = 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--inp", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-total", type=int, default=16384)
    ap.add_argument("--max-gpu-used-mib", type=int, default=4000)
    a = ap.parse_args()
    free, total = torch.cuda.mem_get_info()
    used = (total - free) / 2**20
    if used > a.max_gpu_used_mib:
        sys.exit(f"GPU already uses {used:.0f} MiB (another user?); not starting on a busy shared GPU")
    parts_dir = os.path.join(ROOT, "runs", "lrb", a.name + "_parts")
    os.makedirs(parts_dir, exist_ok=True)
    rows = [json.loads(l) for l in open(a.inp, encoding="utf8")]
    if a.limit:
        rows = rows[: a.limit]
    rid = lambda r: f"{r['dataset']}|{r['split']}|{r['index']}"
    done = set()
    for f in glob.glob(os.path.join(parts_dir, "part_*.npz")):
        done.update(np.load(f, allow_pickle=False)["rec"].tolist())
    todo = [r for r in rows if rid(r) not in done]
    print(f"records {len(rows)}, done {len(done)}, to do {len(todo)}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
    body = model.model
    state = {}

    def make_hook(name):
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            state[name] = h[0].detach()
        return hook

    for L in LAYERS:
        body.layers[L - 1].register_forward_hook(make_hook(f"L{L}"))

    buf, n_parts, t0, n_tok = [], len(glob.glob(os.path.join(parts_dir, "part_*.npz"))), time.time(), 0

    def flush():
        nonlocal buf, n_parts
        if not buf:
            return
        out = {"rec": np.array([b["rec"] for b in buf])}
        for key in buf[0]:
            if key != "rec":
                out[key] = np.stack([b[key] for b in buf]).astype(np.float16)
        np.savez(os.path.join(parts_dir, f"part_{n_parts:06d}.npz"), **out)
        n_parts += 1
        buf = []

    with torch.no_grad():
        for k, r in enumerate(todo):
            ptxt = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True)
            p_ids = tok(ptxt, add_special_tokens=False).input_ids
            o_ids = tok(r["raw_output"] or "", add_special_tokens=False).input_ids[: a.max_total - len(p_ids)]
            if len(o_ids) < 2:
                continue
            ids = torch.tensor([p_ids + o_ids], device="cuda")
            final = body(input_ids=ids).last_hidden_state[0]
            P = len(p_ids)
            feats = {"rec": f"{r['dataset']}|{r['split']}|{r['index']}"}
            for name, h in list(state.items()) + [("Lfinal", final)]:
                out_h = h[P:].float()
                feats[f"{name}_last"] = out_h[-1].cpu().numpy()
                feats[f"{name}_tail"] = out_h[-256:].mean(0).cpu().numpy()
            buf.append(feats)
            n_tok += len(o_ids)
            if len(buf) >= PART:
                flush()
                print(f"{k + 1}/{len(todo)} tokens {n_tok} {time.time() - t0:.0f}s", flush=True)
    flush()
    print("finished", len(todo), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
