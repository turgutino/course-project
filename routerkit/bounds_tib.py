"""Transfer-informed plug-in betting bound: the plug-in bound of bounds_plugin.py with the variance estimate warm-started from a source domain.

Source statistics (mean mu0 and variance var0 of y = (1 - d) / 2 in the source domain) are fixed constants given before the target data are seen, so the bets
stay predictable and the capital process remains a nonnegative martingale under the null: the bound is valid for ANY source statistics (their relevance
only affects tightness). n_eff is the weight of the prior in observations. Idea from Basu (2026, arXiv 2603.08907), implemented here independently from
the description of the method in that note (the paper's own implementation was not read).
"""
import numpy as np


def betting_ucb_tib(d, mu0, var0, n_eff=50.0, delta=0.1, c=0.5, iters=18):
    d = np.asarray(d, float)
    if len(d) == 0:
        return np.inf
    y = (1.0 - d) / 2.0
    n = len(y)
    t = np.arange(1, n + 1)
    mu_hat = (n_eff * mu0 + np.cumsum(y)) / (n_eff + t)
    sig2 = (n_eff * var0 + np.cumsum((y - mu_hat) ** 2)) / (n_eff + t)
    sig2_prev = np.concatenate([[max(var0, 1e-6)], sig2[:-1]])
    lam0 = np.sqrt(2.0 * np.log(1.0 / delta) / (np.maximum(sig2_prev, 1e-6) * t * np.log(1.0 + t)))
    thr = np.log(1.0 / delta)
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        m = (lo + hi) / 2
        lam = np.minimum(lam0, c / max(m, 1e-9))
        if np.log1p(lam * (y - m)).sum() >= thr:
            lo = m
        else:
            hi = m
    return 1.0 - 2.0 * lo
