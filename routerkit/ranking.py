"""Escalation rankings A / B / C of the experiments (ported from lrb_q8.py).

A: P(cheap wrong); B: A / predicted expensive cost; C: A x P(expensive right | cheap wrong) / predicted expensive cost.
Design: task one-hot + normalised length features (+ answer-side probability features).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from .data import PairData
from .signals import zscore_by_task

RANKINGS = ("A", "B", "C")


def _length(d: PairData):
    return np.stack([np.log1p(d.cheap_tokens), np.log1p(d.prompt_tokens)], 1)


def task_onehot(d: PairData):
    names = sorted(set(d.tasks))
    return np.stack([(d.tasks == t).astype(float) for t in names], 1)


def rank_scores(d: PairData, fit_idx, score_idx, cost_floor=1e-4):
    """Fits every sub-model on fit_idx only and returns {"A": ..., "B": ..., "C": ...} scores for score_idx."""
    fit_idx, score_idx = np.asarray(fit_idx), np.asarray(score_idx)
    wrong = (d.s_cheap < 0.5).astype(int)
    exp_right = (d.s_exp >= 0.5).astype(int)
    cef = np.maximum(d.c_exp, cost_floor)
    onehot = task_onehot(d)
    zl = zscore_by_task(_length(d), d.tasks, fit_idx)
    zf = zscore_by_task(d.feats, d.tasks, fit_idx)
    X = np.hstack([onehot, zl, zf])
    p = LogisticRegression(C=1.0, max_iter=3000).fit(X[fit_idx], wrong[fit_idx]).predict_proba(X[score_idx])[:, 1]
    Xc = np.hstack([onehot, zl])
    rid = Ridge(alpha=1.0).fit(Xc[fit_idx], np.log(cef[fit_idx]))
    smear = np.mean(np.exp(np.log(cef[fit_idx]) - rid.predict(Xc[fit_idx])))
    chat = np.exp(rid.predict(Xc[score_idx])) * smear
    fw = fit_idx[wrong[fit_idx] == 1]
    r = LogisticRegression(C=1.0, max_iter=3000).fit(X[fw], exp_right[fw]).predict_proba(X[score_idx])[:, 1]
    return {"A": p, "B": p / chat, "C": p * r / chat}
