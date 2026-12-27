"""Threshold calibration on labelled training data (the honest protocol of experiments/lrb_honest2.py).

Policy: escalate a query to the expensive model when its score is above tau. tau is the one with the smallest cost whose
TRAINING accuracy is at least (always-expensive training accuracy - tol). Fallback: call the expensive model only.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Threshold:
    tau: Optional[float]          # None means: always call the expensive model directly
    train_accuracy: float
    train_cost: float


def choose_threshold(score, s_cheap, s_exp, c_cheap, c_exp, tol=0.05, n_grid=201):
    """score: higher = escalate sooner; s_*: correctness in [0, 1]; c_*: cost of each call. Returns a Threshold."""
    score, s_cheap, s_exp, c_cheap, c_exp = (np.asarray(x, float) for x in (score, s_cheap, s_exp, c_cheap, c_exp))
    if not (len(score) == len(s_cheap) == len(s_exp) == len(c_cheap) == len(c_exp)) or len(score) == 0:
        raise ValueError("inputs must be non-empty and of equal length")
    target = s_exp.mean() - tol
    taus = np.unique(np.quantile(score, np.linspace(0, 1, n_grid)))
    best = Threshold(None, float(s_exp.mean()), float(c_exp.mean()))
    for t in np.concatenate([[-np.inf], taus, [np.inf]]):
        esc = score > t
        acc = np.where(esc, s_exp, s_cheap).mean()
        cost = (c_cheap + np.where(esc, c_exp, 0.0)).mean()
        if acc >= target and cost < best.train_cost:
            best = Threshold(float(t), float(acc), float(cost))
    return best
