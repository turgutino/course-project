"""Validity check of the two finite-sample bounds used in X15 / X16 / X17 (empirical Bernstein and betting).

For several distributions of the per-query loss d in {-1, 0, 1} (the values the cascade loss takes) and sample sizes n, draw many samples
and measure how often the upper confidence bound is at or above the true mean; for a valid one-sided bound with delta = 0.1 the
coverage must be at least 90% (up to Monte-Carlo error). Also reports the mean slack (bound minus true mean).
Usage: python -I experiments/test_bounds.py
"""
import numpy as np

DELTA = 0.1


def eb_ucb(d):
    k = len(d)
    if k < 3:
        return np.inf
    var = d.var(ddof=1)
    return d.mean() + np.sqrt(2 * var * np.log(2 / DELTA) / k) + 7 * np.log(2 / DELTA) * 2 / (3 * (k - 1))


def betting_ucb(d):
    y = (1.0 - d) / 2.0
    cs = np.arange(1, 9) / 10.0
    thr = np.log(len(cs) / DELTA)
    lo, hi = 0.0, 1.0
    for _ in range(18):
        m = (lo + hi) / 2
        lam = cs / max(m, 1e-9)
        logk = np.log1p(lam[:, None] * (y[None, :] - m)).sum(1)
        if logk.max() >= thr:
            lo = m
        else:
            hi = m
    return 1.0 - 2.0 * lo


rng = np.random.default_rng(0)
cases = {"mostly zero (escalate almost always)": (0.02, 0.93, 0.05), "typical (some loss, some gain)": (0.10, 0.80, 0.10),
         "loss heavy": (0.05, 0.40, 0.55), "gain heavy": (0.45, 0.45, 0.10)}     # probabilities of (-1, 0, +1)
print("| distribution | true mean | n | bound | coverage | mean slack |")
print("|---|---|---|---|---|---|")
bad = 0
for name, p in cases.items():
    mu = -p[0] + p[2]
    for n in (100, 400, 1600):
        trials = 800 if n <= 400 else 300
        for bname, fn in (("empirical Bernstein", eb_ucb), ("betting", betting_ucb)):
            ub = np.array([fn(rng.choice([-1, 0, 1], size=n, p=p)) for _ in range(trials)])
            cov = (ub >= mu).mean()
            print(f"| {name} | {mu:+.2f} | {n} | {bname} | {cov:.1%} | {(ub - mu).mean():+.3f} |")
            if cov < 0.90 - 3 * np.sqrt(0.09 / trials):          # allow Monte-Carlo error
                bad += 1
print("INVALID cases:", bad)
