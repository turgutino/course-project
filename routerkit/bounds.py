"""Finite-sample upper confidence bounds for the mean per-query loss d in {-1, 0, 1} (ported from experiments/lrb_x16.py / lrb_x17.py).

Validity was checked by simulation (experiments/test_bounds.py, card in experiments/CARDS.md): coverage 99.6-100% at nominal 90%, i.e. valid but conservative.
"""
import numpy as np


def eb_ucb(d, delta=0.1):
    """Empirical Bernstein upper bound for the mean of d (range 2)."""
    d = np.asarray(d, float)
    k = len(d)
    if k < 3:
        return np.inf
    var = d.var(ddof=1)
    return d.mean() + np.sqrt(2 * var * np.log(2 / delta) / k) + 7 * np.log(2 / delta) * 2 / (3 * (k - 1))


def betting_ucb(d, delta=0.1, grid=8, iters=18):
    """Betting (Waudby-Smith and Ramdas style) upper bound with a fixed grid of bets and a union bound over the grid."""
    d = np.asarray(d, float)
    y = (1.0 - d) / 2.0
    cs = np.arange(1, grid + 1) / (grid + 2.0)
    thr = np.log(len(cs) / delta)
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        m = (lo + hi) / 2
        lam = cs / max(m, 1e-9)
        if np.log1p(lam[:, None] * (y[None, :] - m)).sum(1).max() >= thr:
            lo = m
        else:
            hi = m
    return 1.0 - 2.0 * lo
