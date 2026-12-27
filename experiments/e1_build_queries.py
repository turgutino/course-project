"""E1 step 1: build the shared query table (ARC-Challenge test + stratified MMLU sample). Run once.

Output (new file, refuses to overwrite): <out>  one jsonl row per query:
  id, source, subject, question, choices (list of strings), gold (index)
Usage: python experiments/e1_build_queries.py --out runs/e1/queries.jsonl [--mmlu-n 1500] [--seed 0] [--limit 0]
Needs the `datasets` package and access to the HF datasets allenai/ai2_arc and cais/mmlu (set HF_ENDPOINT for a mirror).
"""
import argparse
import json
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mmlu-n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="debug: keep only the first N rows of each source")
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} already exists; choose a new name (never overwrites)")
    from datasets import load_dataset

    rows = []
    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    for i, r in enumerate(arc):
        labels = r["choices"]["label"]
        if r["answerKey"] not in labels or len(labels) > 5:
            continue
        rows.append(dict(id=f"arc-{r['id']}", source="arc", subject="arc_challenge", question=r["question"],
                         choices=list(r["choices"]["text"]), gold=labels.index(r["answerKey"])))
        if a.limit and i + 1 >= a.limit:
            break

    mmlu = load_dataset("cais/mmlu", "all", split="test")
    by_subject = {}
    for i, r in enumerate(mmlu):
        by_subject.setdefault(r["subject"], []).append(i)
    rnd = random.Random(a.seed)
    per = max(1, a.mmlu_n // len(by_subject))
    picked = []
    for s in sorted(by_subject):
        idx = by_subject[s][:]
        rnd.shuffle(idx)
        picked += idx[:per]
    rnd.shuffle(picked)
    picked = picked[: a.mmlu_n]
    if a.limit:
        picked = picked[: a.limit]
    for i in picked:
        r = mmlu[i]
        rows.append(dict(id=f"mmlu-{i}", source="mmlu", subject=r["subject"], question=r["question"],
                         choices=list(r["choices"]), gold=int(r["answer"])))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "x", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", len(rows), "queries to", a.out,
          {s: sum(r["source"] == s for r in rows) for s in ("arc", "mmlu")})


if __name__ == "__main__":
    main()
