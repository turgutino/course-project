"""Upper confidence bound with ONE predictable plug-in bet (Waudby-Smith and Ramdas, 'Estimating means of bounded random variables by betting', plug-in
lambda sequence). Same interface as routerkit.bounds.betting_ucb, no union bound over a grid of bets (threshold log(1/delta) instead of log(8/delta)).

For per-query loss d in [-1, 1] let y = (1 - d) / 2 in [0, 1]. The capital K_n(m) = prod (1 + lambda_t (y_t - m)) with a predictable lambda_t in [0, c/m]
is a nonnegative martingale when mean(y) = m, so by Ville's inequality P(sup_n K_n(m) >= 1/delta) <= delta. The lower bound L for mean(y) is the largest m
whose capital reaches 1/delta; the upper bound for mean(d) is 1 - 2L. The order of the observations is the order of the array (it must not depend on y).
"""
import numpy as np


def _lambdas(y, delta, c):
    n = len(y)
    t = np.arange(1, n + 1)
    mu_hat = (0.5 + np.cumsum(y)) / (t + 1.0)                       # estimate after t observations
    mu_prev = np.concatenate([[0.5], mu_hat[:-1]])                  # predictable: estimate before observation t
    sq = np.cumsum((y - mu_hat) ** 2)
    sig2 = (0.25 + sq) / (t + 1.0)
    sig2_prev = np.concatenate([[0.25], sig2[:-1]])
    lam = np.sqrt(2.0 * np.log(1.0 / delta) / (sig2_prev * t * np.log(1.0 + t)))
    return lam


def betting_ucb_plugin(d, delta=0.1, c=0.5, iters=18):
    d = np.asarray(d, float)
    if len(d) == 0:
        return np.inf
    y = (1.0 - d) / 2.0
    lam0 = _lambdas(y, delta, c)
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
