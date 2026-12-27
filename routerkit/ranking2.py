"""rank_scores2: rankings with a separate normalisation set (see CARDS.md X23 diagnosis)."""
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from .data import PairData
from .ranking import _length, task_onehot
from .signals import zscore_by_task


def rank_scores2(d: PairData, fit_idx, score_idx, norm_idx=None, cost_floor=1e-4):
    """Like rank_scores, but the per-task feature normalisation uses norm_idx (default: fit_idx). norm_idx may include rows whose LABELS are not used,
    e.g. the unlabelled queries of a new task type (only inputs and the cheap model's own features are needed). Models are still fitted on fit_idx only."""
    if norm_idx is None:
        norm_idx = fit_idx
    fit_idx, score_idx = np.asarray(fit_idx), np.asarray(score_idx)
    wrong = (d.s_cheap < 0.5).astype(int)
    exp_right = (d.s_exp >= 0.5).astype(int)
    cef = np.maximum(d.c_exp, cost_floor)
    onehot = task_onehot(d)
    zl = zscore_by_task(_length(d), d.tasks, norm_idx)
    zf = zscore_by_task(d.feats, d.tasks, norm_idx)
    X = np.hstack([onehot, zl, zf])
    p = LogisticRegression(C=1.0, max_iter=3000).fit(X[fit_idx], wrong[fit_idx]).predict_proba(X[score_idx])[:, 1]
    Xc = np.hstack([onehot, zl])
    rid = Ridge(alpha=1.0).fit(Xc[fit_idx], np.log(cef[fit_idx]))
    smear = np.mean(np.exp(np.log(cef[fit_idx]) - rid.predict(Xc[fit_idx])))
    chat = np.exp(rid.predict(Xc[score_idx])) * smear
    fw = fit_idx[wrong[fit_idx] == 1]
    r = LogisticRegression(C=1.0, max_iter=3000).fit(X[fw], exp_right[fw]).predict_proba(X[score_idx])[:, 1]
    return {"A": p, "B": p / chat, "C": p * r / chat}
