"""Formally valid threshold selection with a finite-sample guarantee (fixed-sequence testing or a union bound).

Loss d = s_exp - s_policy per query. For every candidate threshold the null hypothesis is "the true expected loss exceeds tol". A threshold is
admitted when the betting upper bound on its loss is at most tol.
- rule "fixed-sequence": candidates are ordered from the most conservative (escalate everything, tau = -inf) to the cheapest; each is tested at the
  full delta and the walk stops at the first failure (fixed-sequence testing controls the family-wise error rate at delta without a union bound).
- rule "union": every candidate is tested at delta / (number of candidates); the cheapest admitted one is taken.
Compare routerkit.guarantee.choose_guaranteed (rule "betting"), which takes the cheapest admitted candidate with no correction.
"""
import numpy as np

from .bounds import betting_ucb
from .calibrate import Threshold

RULES = ("fixed-sequence", "union")


def candidate_thresholds(score, max_candidates=60):
    cands = np.concatenate([[-np.inf], np.unique(score)])
    if len(cands) > max_candidates:
        cands = np.concatenate([[-np.inf], np.unique(np.quantile(score, np.linspace(0, 1, max_candidates)))])
    return cands                                           # ascending: tau = -inf escalates everything


def choose_valid(score, s_cheap, s_exp, c_cheap, c_exp, tol=0.05, delta=0.1, rule="fixed-sequence", max_candidates=60):
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    score, s_cheap, s_exp, c_cheap, c_exp = (np.asarray(x, float) for x in (score, s_cheap, s_exp, c_cheap, c_exp))
    if len(score) == 0:
        raise ValueError("empty calibration sample")
    cands = candidate_thresholds(score, max_candidates)
    d_level = delta if rule == "fixed-sequence" else delta / len(cands)
    best = Threshold(None, float(s_exp.mean()), float(c_exp.mean()))
    for t in cands:
        e = score > t
        loss = s_exp - np.where(e, s_exp, s_cheap)
        ok = betting_ucb(loss, d_level) <= tol
        if not ok:
            if rule == "fixed-sequence":
                break
            continue
        cost = float((c_cheap + np.where(e, c_exp, 0.0)).mean())
        if cost < best.train_cost:
            best = Threshold(float(t), float(np.where(e, s_exp, s_cheap).mean()), cost)
    return best
