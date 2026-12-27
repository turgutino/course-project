"""Embed all LLMRouterBench query prompts with a local Qwen3-Embedding model (GPU). Create-only.

Input : data/llmrouterbench_queries.jsonl   (dataset, split, index, origin_query, prompt)
Output: runs/lrb/<name>.npy  (float16, n x dim, rows L2-normalised) and runs/lrb/<name>.keys.jsonl (row -> dataset/split/index)
Pooling: last token (Qwen3-Embedding recommendation) with left padding; no instruction prefix (symmetric document-document similarity).
Text   : the benchmark prompt, truncated to 4000 characters and 512 tokens.
Usage  : python experiments/lrb_embed.py --model models/Qwen3-Embedding-0.6B --name emb_qwen3_0.6b_<TS> [--limit 0]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUERIES = os.path.join(ROOT, "data", "llmrouterbench_queries.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=512)
    a = ap.parse_args()
    out_dir = os.path.join(ROOT, "runs", "lrb")
    os.makedirs(out_dir, exist_ok=True)
    npy, keysf = os.path.join(out_dir, a.name + ".npy"), os.path.join(out_dir, a.name + ".keys.jsonl")
    if os.path.exists(npy) or os.path.exists(keysf):
        sys.exit("output exists; choose a new --name")
    if torch.cuda.memory_allocated() == 0:
        free, total = torch.cuda.mem_get_info()
        if (total - free) / 2**20 > 4000:
            sys.exit(f"GPU already uses {(total - free) / 2**20:.0f} MiB; not starting on a busy shared GPU")

    rows = [json.loads(l) for l in open(QUERIES, encoding="utf8")]
    if a.limit:
        rows = rows[: a.limit]
    texts = [(r["prompt"] or r["origin_query"] or " ") for r in rows]
    order = np.argsort([len(t) for t in texts])          # similar lengths together: less padding
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModel.from_pretrained(a.model, dtype=torch.float16).to("cuda").eval()
    dim = model.config.hidden_size
    emb = np.zeros((len(texts), dim), dtype=np.float16)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(texts), a.batch):
            ix = order[s: s + a.batch]
            enc = tok([texts[i] for i in ix], padding=True, truncation=True, max_length=a.max_tokens,
                      return_tensors="pt").to("cuda")
            h = model(**enc).last_hidden_state[:, -1, :].float()
            h = torch.nn.functional.normalize(h, dim=-1)
            emb[ix] = h.cpu().numpy().astype(np.float16)
            if (s // a.batch) % 50 == 0:
                print(f"{s + len(ix)}/{len(texts)} {time.time() - t0:.0f}s", flush=True)
    np.save(npy, emb)
    with open(keysf, "x", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps([r["dataset"], r["split"], r["index"]]) + "\n")
    print("saved", npy, emb.shape, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
