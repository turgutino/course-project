import numpy as np
import pytest

from routerkit.bounds_plugin import betting_ucb_plugin
from routerkit.guarantee_fs3 import choose_valid_shuffled


def test_plugin_covers_mean():
    rng = np.random.default_rng(1)
    p = (0.1, 0.8, 0.1)
    mu = p[2] - p[0]
    ub = [betting_ucb_plugin(rng.choice([-1, 0, 1], size=300, p=p).astype(float)) for _ in range(150)]
    assert np.mean(np.array(ub) >= mu) >= 0.9


def test_plugin_empty_is_infinite():
    assert betting_ucb_plugin([]) == np.inf


def test_plugin_tightens_with_more_data():
    rng = np.random.default_rng(2)
    x = rng.choice([-1, 0, 1], size=2000, p=(0.05, 0.9, 0.05)).astype(float)
    assert betting_ucb_plugin(x) < betting_ucb_plugin(x[:200])


def test_shuffled_selection_is_label_order_free():
    rng = np.random.default_rng(3)
    n = 600
    wrong = rng.random(n) < 0.35
    score = np.clip(0.30 * wrong + rng.normal(0.35, 0.2, n), 0, 1)
    s_c = (~wrong).astype(float)
    s_e = (rng.random(n) < np.where(wrong, 0.75, 0.97)).astype(float)
    c_c, c_e = np.full(n, 0.03), rng.uniform(0.5, 1.5, n)
    a = choose_valid_shuffled(betting_ucb_plugin, score, s_c, s_e, c_c, c_e, tol=0.05)
    idx = np.random.default_rng(9).permutation(n)                    # same data in another storage order
    b = choose_valid_shuffled(betting_ucb_plugin, score[idx], s_c[idx], s_e[idx], c_c[idx], c_e[idx], tol=0.05)
    assert a.tau is not None and b.tau is not None
    assert abs(a.train_cost - b.train_cost) < 0.2 * a.train_cost         # similar result whichever the storage order


def test_shuffled_rejects_empty():
    with pytest.raises(ValueError):
        choose_valid_shuffled(betting_ucb_plugin, [], [], [], [], [])
