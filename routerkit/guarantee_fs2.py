"""Fixed-sequence threshold selection with a pluggable bound (see guarantee_fs.py). bound(d, delta) -> upper confidence bound on the mean loss."""
import numpy as np

from .calibrate import Threshold
from .guarantee_fs import candidate_thresholds


def choose_valid_with(bound, score, s_cheap, s_exp, c_cheap, c_exp, tol=0.05, delta=0.1, max_candidates=60):
    score, s_cheap, s_exp, c_cheap, c_exp = (np.asarray(x, float) for x in (score, s_cheap, s_exp, c_cheap, c_exp))
    if len(score) == 0:
        raise ValueError("empty calibration sample")
    best = Threshold(None, float(s_exp.mean()), float(c_exp.mean()))
    for t in candidate_thresholds(score, max_candidates):
        e = score > t
        if bound(s_exp - np.where(e, s_exp, s_cheap), delta) > tol:
            break
        cost = float((c_cheap + np.where(e, c_exp, 0.0)).mean())
        if cost < best.train_cost:
            best = Threshold(float(t), float(np.where(e, s_exp, s_cheap).mean()), cost)
    return best
