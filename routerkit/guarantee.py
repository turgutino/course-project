"""Threshold choice with a finite-sample guarantee (ported from lrb_x17.py `choose`).

Loss per query d = s_exp - s_policy (positive = accuracy lost against always-expensive). A candidate threshold is admitted when the chosen
rule's criterion on the calibration queries is at most tol: the plain mean (no guarantee), the empirical Bernstein bound, or the betting bound.
Among admitted thresholds the cheapest wins; if none is admitted the expensive model is always called (zero loss).
"""
import numpy as np

from .bounds import betting_ucb, eb_ucb
from .calibrate import Threshold

RULES = ("plain", "risk", "betting")


def choose_guaranteed(score, s_cheap, s_exp, c_cheap, c_exp, tol=0.05, delta=0.1, rule="betting", max_candidates=60):
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    score, s_cheap, s_exp, c_cheap, c_exp = (np.asarray(x, float) for x in (score, s_cheap, s_exp, c_cheap, c_exp))
    if len(score) == 0:
        raise ValueError("empty calibration sample")
    cands = np.concatenate([[-np.inf], np.unique(score)])
    if rule == "betting" and len(cands) > max_candidates:
        cands = np.concatenate([[-np.inf], np.unique(np.quantile(score, np.linspace(0, 1, max_candidates)))])
    best = Threshold(None, float(s_exp.mean()), float(c_exp.mean()))
    for t in cands:
        e = score > t
        d = s_exp - np.where(e, s_exp, s_cheap)
        crit = d.mean() if rule == "plain" else (eb_ucb(d, delta) if rule == "risk" else betting_ucb(d, delta))
        if crit <= tol:
            cost = float((c_cheap + np.where(e, c_exp, 0.0)).mean())
            if cost < best.train_cost:
                best = Threshold(float(t), float(np.where(e, s_exp, s_cheap).mean()), cost)
    return best
