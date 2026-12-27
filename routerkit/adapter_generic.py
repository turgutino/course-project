"""Generic dataset format for routerkit: one JSON object per line.

Line 1 (header):  {"format": "routerkit-pair-v1", "cheap": "<name>", "expensive": "<name>", "feature_names": ["f1", "f2", ...]}
Other lines:      {"id": "...", "task": "...",
                   "cheap": {"score": 0..1, "cost": usd, "ptok": prompt tokens, "ctok": completion tokens, "features": [numbers in header order]},
                   "expensive": {"score": 0..1, "cost": usd}}
`score` is correctness in [0, 1] (1 = correct). A new dataset only has to be written in this format (one conversion script) to use every
routerkit evaluation.
"""
import json

import numpy as np

from .data import PairData

FORMAT = "routerkit-pair-v1"


def export_pair_jsonl(d: PairData, path, cheap, expensive, feature_names):
    with open(path, "x", encoding="utf8") as f:
        f.write(json.dumps({"format": FORMAT, "cheap": cheap, "expensive": expensive, "feature_names": list(feature_names)}) + "\n")
        for i, key in enumerate(d.keys):
            f.write(json.dumps({
                "id": "|".join(str(x) for x in key), "task": str(d.tasks[i]),
                "cheap": {"score": float(d.s_cheap[i]), "cost": float(d.c_cheap[i]), "ptok": float(d.prompt_tokens[i]),
                          "ctok": float(d.cheap_tokens[i]), "features": [float(x) for x in d.feats[i]]},
                "expensive": {"score": float(d.s_exp[i]), "cost": float(d.c_exp[i])}}) + "\n")


def load_generic_pair(path):
    with open(path, encoding="utf8") as f:
        head = json.loads(f.readline())
        if head.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} file")
        names = head["feature_names"]
        keys, tasks, rows, feats = [], [], [], []
        for ln, line in enumerate(f, start=2):
            r = json.loads(line)
            try:
                c, e = r["cheap"], r["expensive"]
                x = c["features"]
                if len(x) != len(names):
                    raise ValueError(f"line {ln}: {len(x)} features, header has {len(names)}")
                keys.append(r["id"])
                tasks.append(r["task"])
                rows.append((c["score"], e["score"], c["cost"], e["cost"], c["ptok"], c["ctok"]))
                feats.append(x)
            except KeyError as ex:
                raise ValueError(f"line {ln}: missing field {ex}") from None
    A = np.array(rows, float)
    d = PairData(keys, np.array(tasks), A[:, 0], A[:, 1], A[:, 2], A[:, 3], A[:, 4], A[:, 5], np.array(feats, float))
    return d, head
