"""X25 step 2a: are the candidate-model lists of RouterEval pools shared across tasks? (read-only, restricted unpickler, prints a table)
Usage: python -I experiments/routereval_models.py <extracted_dir> task1 task2 ...
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inspect_pickle as ip

root = sys.argv[1]
tasks = sys.argv[2:]
sets = {}
for t in tasks:
    obj = ip.Safe(open(os.path.join(root, f"{t}_router_dataset.pkl"), "rb")).load()
    for pool in ("easy", "hard"):
        for k, v in obj[pool].items():
            for setting, d in v.items():
                sets[(t, pool, k, setting)] = (list(d["model"]), d["data"]["train_score"].shape, d["data"]["test_score"].shape)
print("task | pool | k | setting | n models | train shape | test shape")
for key, (m, tr, te) in sorted(sets.items()):
    print(key, len(m), tr, te)
print()
for pool in ("easy", "hard"):
    ks = sorted({k for (t, p, k, s) in sets if p == pool})
    for k in ks:
        for setting in ("all_strong", "all_weak", "strong_to_weak"):
            lists = [tuple(sets[(t, pool, k, setting)][0]) for t in tasks if (t, pool, k, setting) in sets]
            same = len(set(lists)) == 1
            inter = set(lists[0]).intersection(*[set(x) for x in lists[1:]]) if lists else set()
            print(pool, k, setting, "identical model list across tasks:", same, "| models in common:", len(inter), "of", len(lists[0]) if lists else 0)
