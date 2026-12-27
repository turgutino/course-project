"""E0 analysis: calibration of Decider confidence on JevBench rows produced by e0_decider_calibration.py.

Usage: python experiments/e0_analyze.py runs/e0/orig.jsonl [runs/e0/rev.jsonl] [--out runs/e0/report.md]

Definitions (fixed in advance, see experiments/CARDS.md):
  confidence = p_max (top-label); correct = argmax == expected.
  ECE10 = 10 equal-width bins; ECE_em = 10 equal-mass bins.
  Brier = multi-class sum over classes of (p_k - 1[k = expected])^2 (binary noul tasks therefore = 2 (p - y)^2).
  AUROC = P(confidence of a correct item > confidence of a wrong item), ties = 0.5.
  conf_repo = the repo's normalized confidence (choice/score only), ECE shown separately.
"""
import argparse
import json
import random

import numpy as np


def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf8")]
    ok = [r for r in rows if "error" not in r]
    return ok, [r for r in rows if "error" in r]


def ece(conf, corr, bins="width", n_bins=10):
    conf, corr = np.asarray(conf, float), np.asarray(corr, float)
    if len(conf) == 0:
        return float("nan")
    if bins == "width":
        idx = np.minimum((conf * n_bins).astype(int), n_bins - 1)
        groups = [np.where(idx == b)[0] for b in range(n_bins)]
    else:
        order = np.argsort(conf, kind="stable")
        groups = np.array_split(order, n_bins)
    total = 0.0
    for g in groups:
        if len(g):
            total += len(g) / len(conf) * abs(corr[g].mean() - conf[g].mean())
    return total


def brier(rows):
    s = 0.0
    for r in rows:
        s += sum((p - (1.0 if k == r["expected"] else 0.0)) ** 2 for k, p in r["probs"].items())
    return s / len(rows)


def auroc(conf, corr):
    conf, corr = np.asarray(conf, float), np.asarray(corr, int)
    pos, neg = conf[corr == 1], conf[corr == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return (gt + 0.5 * eq) / (len(pos) * len(neg))


def boot_ci(fn, n, reps=1000, seed=0):
    rnd = random.Random(seed)
    vals = []
    for _ in range(reps):
        idx = [rnd.randrange(n) for _ in range(n)]
        vals.append(fn(idx))
    vals = [v for v in vals if v == v]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def block(rows, label):
    n = len(rows)
    if n == 0:
        return f"| {label} | 0 | | | | | | | |"
    conf = np.array([r["pmax"] for r in rows])
    corr = np.array([r["correct"] for r in rows])
    e = ece(conf, corr)
    lo, hi = boot_ci(lambda ix: ece(conf[ix], corr[ix]), n)
    rep = [r for r in rows if r.get("conf_repo") is not None]
    e_rep = ece([r["conf_repo"] for r in rep], [r["correct"] for r in rep]) if rep else float("nan")
    return (f"| {label} | {n} | {corr.mean():.3f} | {conf.mean():.3f} | {e:.3f} [{lo:.3f}, {hi:.3f}] | "
            f"{ece(conf, corr, 'mass'):.3f} | {brier(rows):.3f} | {auroc(conf, corr):.3f} | "
            f"{e_rep:.3f} (n={len(rep)}) |")


def reliability(rows, n_bins=10):
    conf = np.array([r["pmax"] for r in rows])
    corr = np.array([r["correct"] for r in rows])
    idx = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    out = ["| bin | n | mean conf | accuracy |", "|---|---|---|---|"]
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out.append(f"| {b / n_bins:.1f}-{(b + 1) / n_bins:.1f} | {m.sum()} | {conf[m].mean():.3f} | {corr[m].mean():.3f} |")
    return "\n".join(out)


HEAD = ("| slice | n | acc | mean conf | ECE10 [95% CI] | ECE equal-mass | Brier | AUROC | ECE of conf_repo |\n"
        "|---|---|---|---|---|---|---|---|---|")


def report(path_orig, path_rev):
    orig, err = load(path_orig)
    out = [f"# E0 report\n\nInput: {path_orig}; rows ok {len(orig)}, errors {len(err)}.\n"]
    out += ["## Calibration (original option order)\n", HEAD, block(orig, "all")]
    for k in ("noul", "choice", "score"):
        out.append(block([r for r in orig if r["type"] == k], f"type={k}"))
    for k in ("easy", "original", "hard"):
        out.append(block([r for r in orig if r["subset"] == k], f"subset={k}"))
    out += ["\n## Reliability (all, 10 equal-width bins)\n", reliability(orig)]
    wrong = [r for r in orig if not r["correct"]]
    out.append(f"\nWrong answers: {len(wrong)}; with pmax >= 0.9: {sum(r['pmax'] >= 0.9 for r in wrong)}.")
    if path_rev:
        rev, err2 = load(path_rev)
        by = {r["id"]: r for r in orig}
        pairs = [(by[r["id"]], r) for r in rev if r["id"] in by]
        agree = np.mean([a["pred"] == b["pred"] for a, b in pairs]) if pairs else float("nan")
        acc_o = np.mean([a["correct"] for a, _ in pairs]) if pairs else float("nan")
        acc_r = np.mean([b["correct"] for _, b in pairs]) if pairs else float("nan")
        out += ["\n## Option-order check (choice tasks, reversed order)\n",
                f"paired n={len(pairs)}; prediction agreement {agree:.3f}; accuracy orig {acc_o:.3f} vs reversed {acc_r:.3f}; "
                f"errors in rev run: {len(err2)}.\n", HEAD, block([a for a, _ in pairs], "choice orig"),
                block([b for _, b in pairs], "choice reversed")]
    out.append("\n## Latency\n")
    out.append(f"median {np.median([r['sec'] for r in orig]):.3f} s/task, mean {np.mean([r['sec'] for r in orig]):.3f} s/task.")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("orig")
    ap.add_argument("rev", nargs="?")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    text = report(a.orig, a.rev)
    print(text)
    if a.out:
        open(a.out, "w", encoding="utf8").write(text)
