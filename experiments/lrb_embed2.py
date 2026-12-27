"""Embed LLMRouterBench prompts with a local Qwen3-Embedding model (GPU). Resumable, create-only. Supersedes lrb_embed.py.

Why a new version: the first full run was killed silently after 304 s and left nothing. This one writes a part file every
PART rows (runs/lrb/<name>_parts/part_XXXXXX.npz with row ids + float16 vectors) and, when restarted with the same --name,
skips rows already stored. At the end it assembles runs/lrb/<name>.npy and <name>.keys.jsonl (refuses to overwrite them).

Usage: python experiments/lrb_embed2.py --model models/Qwen3-Embedding-0.6B --name emb_qwen3_0.6b_<TS>
Launch detached: setsid nohup python ... > logs/<name>.log 2>&1 < /dev/null &
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUERIES = os.path.join(ROOT, "data", "llmrouterbench_queries.jsonl")
PART = 4096


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-gpu-used-mib", type=int, default=4000)
    a = ap.parse_args()
    out_dir = os.path.join(ROOT, "runs", "lrb")
    parts_dir = os.path.join(out_dir, a.name + "_parts")
    npy, keysf = os.path.join(out_dir, a.name + ".npy"), os.path.join(out_dir, a.name + ".keys.jsonl")
    if os.path.exists(npy) or os.path.exists(keysf):
        sys.exit("final output exists; choose a new --name")
    os.makedirs(parts_dir, exist_ok=True)

    free, total = torch.cuda.mem_get_info()
    used = (total - free) / 2**20
    if used > a.max_gpu_used_mib:
        sys.exit(f"GPU already uses {used:.0f} MiB (another user?); not starting on a busy shared GPU")

    rows = [json.loads(l) for l in open(QUERIES, encoding="utf8")]
    texts = [(r["prompt"] or r["origin_query"] or " ") for r in rows]
    order = np.argsort([len(t) for t in texts], kind="stable")
    done = set()
    for f in glob.glob(os.path.join(parts_dir, "part_*.npz")):
        done.update(np.load(f)["ids"].tolist())
    todo = [int(i) for i in order if int(i) not in done]
    print(f"rows {len(texts)}, already stored {len(done)}, to do {len(todo)}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModel.from_pretrained(a.model, dtype=torch.float16).to("cuda").eval()
    t0 = time.time()
    buf_ids, buf_vec = [], []
    n_parts = len(glob.glob(os.path.join(parts_dir, "part_*.npz")))

    def flush():
        nonlocal buf_ids, buf_vec, n_parts
        if not buf_ids:
            return
        p = os.path.join(parts_dir, f"part_{n_parts:06d}.npz")
        np.savez(p, ids=np.array(buf_ids, dtype=np.int64), vec=np.concatenate(buf_vec).astype(np.float16))
        n_parts += 1
        buf_ids, buf_vec = [], []

    with torch.no_grad():
        for s in range(0, len(todo), a.batch):
            ix = todo[s: s + a.batch]
            enc = tok([texts[i] for i in ix], padding=True, truncation=True, max_length=a.max_tokens,
                      return_tensors="pt").to("cuda")
            h = model(**enc).last_hidden_state[:, -1, :].float()
            h = torch.nn.functional.normalize(h, dim=-1)
            buf_ids += ix
            buf_vec.append(h.cpu().numpy())
            if len(buf_ids) >= PART:
                flush()
                print(f"{s + len(ix)}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    flush()

    dim = model.config.hidden_size
    emb = np.zeros((len(texts), dim), dtype=np.float16)
    seen = 0
    for f in sorted(glob.glob(os.path.join(parts_dir, "part_*.npz"))):
        z = np.load(f)
        emb[z["ids"]] = z["vec"]
        seen += len(z["ids"])
    if seen != len(texts):
        sys.exit(f"incomplete: {seen}/{len(texts)} rows stored; rerun with the same --name to resume")
    np.save(npy, emb)
    with open(keysf, "x", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps([r["dataset"], r["split"], r["index"]]) + "\n")
    print("saved", npy, emb.shape, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
