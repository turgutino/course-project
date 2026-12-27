"""Direct (pre-answer) router: decide before any model runs, using query-only features (ported from lrb_x7.py).

Score = P(cheap wrong) x P(expensive right | cheap wrong) / predicted expensive cost; a query above the threshold goes to the expensive
model only (the cheap model is not paid), otherwise to the cheap model only.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge

from .data import PairData
from .ranking import task_onehot
from .signals import zscore_by_task


def direct_scores(d: PairData, E, fit_idx, score_idx, n_components=32, cost_floor=1e-4):
    fit_idx, score_idx = np.asarray(fit_idx), np.asarray(score_idx)
    wrong = (d.s_cheap < 0.5).astype(int)
    exp_right = (d.s_exp >= 0.5).astype(int)
    cef = np.maximum(d.c_exp, cost_floor)
    onehot = task_onehot(d)
    lp = np.log1p(d.prompt_tokens)[:, None]
    pca = PCA(n_components=n_components, random_state=0).fit(E[fit_idx])
    Z = pca.transform(E)
    Z = (Z - Z[fit_idx].mean(0)) / (Z[fit_idx].std(0) + 1e-9)
    L2 = zscore_by_task(lp, d.tasks, fit_idx, clip=np.inf)
    X = np.hstack([onehot, L2, Z])
    p = LogisticRegression(C=1.0, max_iter=3000).fit(X[fit_idx], wrong[fit_idx]).predict_proba(X[score_idx])[:, 1]
    Xc = np.hstack([onehot, lp])
    rid = Ridge(alpha=1.0).fit(Xc[fit_idx], np.log(cef[fit_idx]))
    smear = np.mean(np.exp(np.log(cef[fit_idx]) - rid.predict(Xc[fit_idx])))
    chat = np.exp(rid.predict(Xc[score_idx])) * smear
    fw = fit_idx[wrong[fit_idx] == 1]
    r = LogisticRegression(C=1.0, max_iter=3000).fit(X[fw], exp_right[fw]).predict_proba(X[score_idx])[:, 1]
    return p * r / chat


def direct_outcome(d: PairData, esc, idx):
    """esc True = expensive model only. Returns (mean accuracy, total cost) on rows idx."""
    return np.where(esc, d.s_exp[idx], d.s_cheap[idx]).mean(), np.where(esc, d.c_exp[idx], d.c_cheap[idx]).sum()
