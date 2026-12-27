"""Loader for query embeddings stored as <prefix>.npy plus <prefix>.keys.jsonl (one JSON [dataset, split, index] per row)."""
import json

import numpy as np


def load_embeddings(prefix, keys):
    """Returns a float32 matrix with one row per key (keys are (dataset, split, index) tuples as in PairData.keys)."""
    E = np.load(prefix + ".npy").astype(np.float32)
    row = {tuple(json.loads(line)): i for i, line in enumerate(open(prefix + ".keys.jsonl", encoding="utf8"))}
    missing = [k for k in keys if tuple(k) not in row]
    if missing:
        raise KeyError(f"{len(missing)} keys without embedding, first: {missing[0]}")
    return E[[row[tuple(k)] for k in keys]]
