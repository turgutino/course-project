"""Same routers and metrics as lrb_baselines.py, but kNN uses precomputed dense embeddings (cosine) instead of TF-IDF.

Usage: python experiments/lrb_baselines2.py --setting L|P --emb runs/lrb/<name> --out runs/lrb/baselines_L_emb_<TS>.md
(<name> without extension: reads <name>.npy and <name>.keys.jsonl written by lrb_embed.py)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import lrb_baselines as base


def make_emb_knn(emb_prefix):
    E = np.load(emb_prefix + ".npy").astype(np.float32)
    keys = [tuple(json.loads(l)) for l in open(emb_prefix + ".keys.jsonl", encoding="utf8")]
    row = {k: i for i, k in enumerate(keys)}

    def knn(qkeys, S_target, fold, k=base.K):
        X = E[[row[k_] for k_ in qkeys]]
        pred = np.zeros_like(S_target)
        for f in range(base.FOLDS):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            for s in range(0, len(te), 500):
                sims = X[te[s:s + 500]] @ X[tr].T
                nb = np.argpartition(-sims, k, axis=1)[:, :k]
                w = np.take_along_axis(sims, nb, axis=1).clip(min=0) + 1e-6
                pred[te[s:s + 500]] = (S_target[tr][nb] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
            print(f"  emb-knn fold {f + 1}/{base.FOLDS} done", flush=True)
        return pred
    return knn


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=["L", "P"], required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit("exists; choose a new name")
    base.knn_predict = make_emb_knn(a.emb)
    base.load_texts = lambda keys: keys           # kNN receives the keys and looks the embeddings up
    text = base.setting_L(a.out) if a.setting == "L" else base.setting_P(a.out)
    text = f"(kNN here uses embeddings from {os.path.basename(a.emb)}, cosine similarity)\n\n" + text
    print(text)
    open(a.out, "x", encoding="utf8").write(text)
