"""E1 step 2: one model answers every query in the shared table with ONE forward pass (option-letter logits).

Output: one jsonl row per query (append-only, resumable, refuses to start without a new unique --out name pattern
only in the sense that existing rows are skipped, never rewritten):
  id, model, probs (list over valid letters), pred, gold, correct, pmax, margin, entropy, mass_valid, in_tokens, sec
Usage (pin the GPU first!):
  CUDA_VISIBLE_DEVICES=1 python experiments/e1_run.py --model Qwen/Qwen3-1.7B --queries runs/e1/queries.jsonl \
      --out runs/e1/qwen3-1.7b_<TS>.jsonl [--limit 20] [--batch 16]
`--model` can be a HF id or a local folder. Uses the chat template when the tokenizer has one (thinking disabled).
"""
import argparse
import json
import math
import os
import time

LETTERS = "ABCDE"


def build_prompt(tok, q):
    n = len(q["choices"])
    body = q["question"].strip() + "\n\n" + "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(q["choices"]))
    instr = ("Answer the following multiple-choice question. Reply with only the letter of the correct answer.\n\n"
             + body)
    if getattr(tok, "chat_template", None):
        msgs = [{"role": "user", "content": instr}]
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return text, n
    return instr + "\n\nAnswer:", n


def letter_ids(tok):
    ids = []
    for L in LETTERS:
        enc = tok.encode(L, add_special_tokens=False)
        if len(enc) != 1:
            raise SystemExit(f"letter {L!r} is not a single token for this tokenizer: {enc}")
        ids.append(enc[0])
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    queries = [json.loads(l) for l in open(a.queries, encoding="utf8")]
    if a.limit:
        queries = queries[: a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out, encoding="utf8")}
    todo = [q for q in queries if q["id"] not in done]
    if not todo:
        print("nothing to do")
        return

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lid = letter_ids(tok)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
    print("loaded", a.model, "device", next(model.parameters()).device, "letters", lid, flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "a", encoding="utf8") as fo:
        for s in range(0, len(todo), a.batch):
            chunk = todo[s: s + a.batch]
            prompts = [build_prompt(tok, q) for q in chunk]
            enc = tok([p for p, _ in prompts], return_tensors="pt", padding=True).to("cuda")
            t0 = time.time()
            with torch.no_grad():
                logits = model(**enc).logits[:, -1, :].float()
            sec = (time.time() - t0) / len(chunk)
            full = torch.softmax(logits, -1)
            for j, q in enumerate(chunk):
                n = prompts[j][1]
                sel = logits[j, lid[:n]]
                p = torch.softmax(sel, -1).tolist()
                mass = float(full[j, lid[:n]].sum())
                top = sorted(p, reverse=True)
                pred = max(range(n), key=lambda i: p[i])
                row = dict(id=q["id"], model=a.model, probs=p, pred=pred, gold=q["gold"],
                           correct=int(pred == q["gold"]), pmax=top[0], margin=top[0] - top[1],
                           entropy=-sum(x * math.log(x) for x in p if x > 0), mass_valid=mass,
                           in_tokens=int(enc["attention_mask"][j].sum()), sec=round(sec, 4))
                fo.write(json.dumps(row) + "\n")
            fo.flush()
            print(s + len(chunk), "/", len(todo), flush=True)


if __name__ == "__main__":
    main()
