import numpy as np

from routerkit.bounds_plugin import betting_ucb_plugin
from routerkit.bounds_tib import betting_ucb_tib
from routerkit.data import PairData
from routerkit.ranking import rank_scores
from routerkit.ranking2 import rank_scores2


def test_tib_valid_with_misleading_prior():
    rng = np.random.default_rng(4)
    p = (0.1, 0.8, 0.1)
    mu = p[2] - p[0]
    ub = [betting_ucb_tib(rng.choice([-1, 0, 1], size=300, p=p).astype(float), mu0=0.9, var0=0.01) for _ in range(150)]
    assert np.mean(np.array(ub) >= mu) >= 0.9


def test_tib_good_prior_not_wider():
    rng = np.random.default_rng(5)
    p = (0.02, 0.96, 0.02)
    diffs = []
    for _ in range(60):
        x = rng.choice([-1, 0, 1], size=150, p=p).astype(float)
        y = (1 - x) / 2
        diffs.append(betting_ucb_tib(x, mu0=0.5, var0=0.02) - betting_ucb_plugin(x))
    assert np.mean(diffs) <= 0.005


def _pairdata(n_per=150, seed=6):
    rng = np.random.default_rng(seed)
    tasks = np.array(["a"] * n_per + ["b"] * n_per + ["new"] * n_per)
    n = len(tasks)
    feats = rng.normal(size=(n, 3)) + (tasks == "new")[:, None] * 5.0          # the new task lives on another scale
    wrong = feats[:, 0] - (tasks == "new") * 5.0 + rng.normal(size=n) * 0.5 > 0.2
    s_c = (~wrong).astype(float)
    s_e = (rng.random(n) < 0.9).astype(float)
    return PairData([("d", "s", i) for i in range(n)], tasks, s_c, s_e, np.full(n, 0.02), rng.uniform(0.5, 1.5, n),
                    rng.uniform(50, 500, n), rng.uniform(100, 3000, n), feats)


def test_rank_scores2_fixes_unseen_task_constant_scores():
    d = _pairdata()
    fit = np.where(d.tasks != "new")[0]
    new = np.where(d.tasks == "new")[0]
    s_old = rank_scores(d, fit, new)["C"]
    s_new = rank_scores2(d, fit, new, norm_idx=np.concatenate([fit, new]))["C"]
    assert np.ptp(s_old) < 1e-12              # unseen task zeroed: constant scores (the X23 bug)
    assert np.std(s_new) > 1e-4
