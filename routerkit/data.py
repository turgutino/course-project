"""Dataset adapter for per-(query, model) records. First adapter: LLMRouterBench compact file + own-probability feature file."""
import collections
import json
from dataclasses import dataclass

import numpy as np

from .signals import PROB_FEATS


@dataclass
class PairData:
    """One cheap/expensive pair on the queries they share. All arrays are aligned row by row."""
    keys: list            # (dataset, split, index)
    tasks: np.ndarray     # task label per query
    s_cheap: np.ndarray
    s_exp: np.ndarray
    c_cheap: np.ndarray
    c_exp: np.ndarray
    prompt_tokens: np.ndarray
    cheap_tokens: np.ndarray
    feats: np.ndarray     # answer-side features of the cheap model

    def __len__(self):
        return len(self.keys)


def load_feature_file(path):
    feat = {}
    for line in open(path, encoding="utf8"):
        r = json.loads(line)
        if "error" not in r:
            feat[(r["dataset"], r["split"], r["index"])] = r
    return feat


def load_lrb_pair(compact_path, feat_path, cheap, expensive, skip_prefix="arenahard"):
    feat = load_feature_file(feat_path)
    tab = collections.defaultdict(dict)
    for line in open(compact_path, encoding="utf8"):
        r = json.loads(line)
        if r["model"] in (cheap, expensive) and r["score"] is not None and not r["dataset"].startswith(skip_prefix):
            tab[(r["dataset"], r["split"], r["model"])][r["index"]] = (float(r["score"]), float(r["cost"] or 0), float(r["ptok"] or 0), float(r["ctok"] or 0))
    keys, rows, F = [], [], []
    for d, s in sorted({(d, s) for d, s, _ in tab}):
        if (d, s, cheap) not in tab or (d, s, expensive) not in tab:
            continue
        for i in sorted(set(tab[(d, s, cheap)]) & set(tab[(d, s, expensive)])):
            if (d, s, i) in feat:
                keys.append((d, s, i))
                rows.append(tab[(d, s, cheap)][i] + tab[(d, s, expensive)][i])
                F.append([feat[(d, s, i)][k] for k in PROB_FEATS])
    A = np.array(rows)
    return PairData(keys, np.array([f"{k[0]}/{k[1]}" for k in keys]), A[:, 0], A[:, 4], A[:, 1], A[:, 5], A[:, 2], A[:, 3], np.array(F))
