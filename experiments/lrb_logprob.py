"""Teacher-forced confidence features of a model's OWN benchmark outputs (token probabilities are not in LLMRouterBench).

For every record (prompt, raw_output) the model reads  chat_template(user=prompt) + raw_output  in ONE forward pass (no generation),
and from its next-token distribution at each output position we compute, over the scored output tokens:
  mean_lp, min_lp, p05_lp (5th percentile of token log-prob), frac_p_lt_half (share of tokens with p < 0.5),
  mean_ent (mean entropy, nats), mean_margin (mean top1 - top2 probability),
  tail_* : the same means over the last 256 scored tokens, n_scored, truncated (1 if the output was cut at the length cap).
Caveat: the benchmark generated these outputs with its own serving stack (sampling settings, chat template details unknown), so these
are probabilities of the text under the model with the default chat template, not the exact sampling-time probabilities.
Output: one jsonl row per record (append-only, resumable by (dataset, split, index)). Refuses to start on a busy shared GPU.
Usage: python experiments/lrb_logprob.py --model models/Qwen3-8B --inp data/lrb_Qwen3-8B_outputs.jsonl --out runs/lrb/logprob_qwen3-8b_<TS>.jsonl
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def feats(lp, ent, mar):
    out = {}
    for tag, sl in (("", slice(None)), ("tail_", slice(-256, None))):
        a, e, m = lp[sl], ent[sl], mar[sl]
        out[tag + "mean_lp"] = float(a.mean())
        out[tag + "min_lp"] = float(a.min())
        out[tag + "p05_lp"] = float(np.percentile(a, 5))
        out[tag + "frac_p_lt_half"] = float((a < np.log(0.5)).mean())
        out[tag + "mean_ent"] = float(e.mean())
        out[tag + "mean_margin"] = float(m.mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-total", type=int, default=16384)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-gpu-used-mib", type=int, default=4000)
    a = ap.parse_args()
    free, total = torch.cuda.mem_get_info()
    used = (total - free) / 2**20
    if used > a.max_gpu_used_mib:
        sys.exit(f"GPU already uses {used:.0f} MiB (another user?); not starting on a busy shared GPU")

    rows = [json.loads(l) for l in open(a.inp, encoding="utf8")]
    if a.limit:
        rows = rows[: a.limit]
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out, encoding="utf8"):
            r = json.loads(l)
            done.add((r["dataset"], r["split"], r["index"]))
    todo = [r for r in rows if (r["dataset"], r["split"], r["index"]) not in done]
    print(f"records {len(rows)}, done {len(done)}, to do {len(todo)}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
    body, head = model.model, model.lm_head
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t0, n_tok = time.time(), 0
    with open(a.out, "a", encoding="utf8") as fo, torch.no_grad():
        for k, r in enumerate(todo):
            ptxt = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True)
            p_ids = tok(ptxt, add_special_tokens=False).input_ids
            o_ids = tok(r["raw_output"] or "", add_special_tokens=False).input_ids
            truncated = 0
            room = a.max_total - len(p_ids)
            if len(o_ids) > room:
                o_ids, truncated = o_ids[:room], 1
            if len(o_ids) < 2:
                fo.write(json.dumps(dict(dataset=r["dataset"], split=r["split"], index=r["index"], error="empty output")) + "\n")
                continue
            ids = torch.tensor([p_ids + o_ids], device="cuda")
            h = body(input_ids=ids).last_hidden_state[0]                     # L x d
            P = len(p_ids)
            pos = torch.arange(P - 1, ids.shape[1] - 1, device="cuda")       # positions predicting output tokens
            tgt = ids[0, P:]
            lps, ents, mars = [], [], []
            for s in range(0, len(pos), 1024):
                logits = head(h[pos[s:s + 1024]]).float()
                logp = torch.log_softmax(logits, -1)
                p = logp.exp()
                lps.append(logp.gather(1, tgt[s:s + 1024, None])[:, 0])
                ents.append(-(p * logp).sum(-1))
                top2 = p.topk(2, dim=-1).values
                mars.append(top2[:, 0] - top2[:, 1])
            lp, ent, mar = (torch.cat(x).cpu().numpy() for x in (lps, ents, mars))
            row = dict(dataset=r["dataset"], split=r["split"], index=r["index"], n_scored=int(len(o_ids)), truncated=truncated,
                       score=r["score"], **feats(lp, ent, mar))
            fo.write(json.dumps(row) + "\n")
            n_tok += len(o_ids)
            if k % 50 == 0:
                fo.flush()
                print(f"{k + 1}/{len(todo)} tokens {n_tok} {time.time() - t0:.0f}s", flush=True)
    print("finished", len(todo), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
