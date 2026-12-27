"""Escalation ranking and decision rule."""
import numpy as np


def cost_aware_score(p_cheap_wrong, p_exp_right_given_wrong, exp_cost_pred, floor=1e-4):
    """Ranking C of the experiments: P(cheap wrong) x P(expensive right | cheap wrong) / predicted expensive cost."""
    return np.asarray(p_cheap_wrong, float) * np.asarray(p_exp_right_given_wrong, float) / np.maximum(np.asarray(exp_cost_pred, float), floor)


def apply_threshold(score, threshold):
    """Returns an array: 0 keep the cheap answer, 1 escalate after the cheap answer, 2 call the expensive model only."""
    score = np.asarray(score, float)
    if threshold.tau is None:
        return np.full(len(score), 2, int)
    return (score > threshold.tau).astype(int)
