"""Fixed-sequence selection with a pluggable bound and a fixed random permutation of the calibration losses (guarantee_fs2.py without the order problem).

Order-dependent bounds (the plug-in betting bound) are valid for any order that is fixed independently of the labels, but they are efficient only when the
order is exchangeable; calibration data are often stored grouped by task, so the losses are permuted with a fixed seed before the bound is computed.
"""
import numpy as np

from .calibrate import Threshold
from .guarantee_fs import candidate_thresholds


def choose_valid_shuffled(bound, score, s_cheap, s_exp, c_cheap, c_exp, tol=0.05, delta=0.1, max_candidates=60, order_seed=0):
    score, s_cheap, s_exp, c_cheap, c_exp = (np.asarray(x, float) for x in (score, s_cheap, s_exp, c_cheap, c_exp))
    if len(score) == 0:
        raise ValueError("empty calibration sample")
    perm = np.random.default_rng(order_seed).permutation(len(score))      # fixed, independent of the labels
    best = Threshold(None, float(s_exp.mean()), float(c_exp.mean()))
    for t in candidate_thresholds(score, max_candidates):
        e = score > t
        if bound((s_exp - np.where(e, s_exp, s_cheap))[perm], delta) > tol:
            break
        cost = float((c_cheap + np.where(e, c_exp, 0.0)).mean())
        if cost < best.train_cost:
            best = Threshold(float(t), float(np.where(e, s_exp, s_cheap).mean()), cost)
    return best
