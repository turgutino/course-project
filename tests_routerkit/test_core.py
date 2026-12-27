import numpy as np
import pytest

from routerkit import betting_ucb, eb_ucb, choose_threshold, apply_threshold, cost_aware_score, CrossFitWrongness


def test_bounds_cover_mean():
    rng = np.random.default_rng(0)
    p = (0.1, 0.8, 0.1)
    mu = p[2] - p[0]
    for fn in (eb_ucb, betting_ucb):
        ub = [fn(rng.choice([-1, 0, 1], size=300, p=p)) for _ in range(100)]
        assert np.mean(np.array(ub) >= mu) >= 0.9


def test_bounds_small_sample():
    assert eb_ucb(np.array([0.0, 1.0])) == np.inf


def test_threshold_never_below_target():
    rng = np.random.default_rng(1)
    n = 2000
    wrong = rng.random(n) < 0.4
    score = wrong * 0.5 + rng.random(n) * 0.6
    s_c = (~wrong).astype(float)
    s_e = (rng.random(n) < 0.9).astype(float)
    c_c, c_e = np.full(n, 0.01), np.full(n, 1.0)
    th = choose_threshold(score, s_c, s_e, c_c, c_e, tol=0.05)
    assert th.train_accuracy >= s_e.mean() - 0.05 - 1e-12
    assert th.train_cost <= c_e.mean()


def test_fallback_is_expensive_only():
    n = 50
    th = choose_threshold(np.zeros(n), np.zeros(n), np.ones(n), np.full(n, 0.1), np.ones(n), tol=0.0)
    assert th.tau is None and (apply_threshold(np.zeros(n), th) == 2).all()


def test_cost_aware_score_prefers_cheap_escalation():
    s = cost_aware_score([0.5, 0.5], [1.0, 1.0], [1.0, 2.0])
    assert s[0] > s[1]


def test_input_validation():
    with pytest.raises(ValueError):
        choose_threshold([], [], [], [], [])


def test_crossfit_oof_shape_and_signal():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] + 0.3 * rng.normal(size=400) > 0).astype(int)
    m = CrossFitWrongness()
    oof = m.oof_scores(X, y)
    assert oof.shape == (400,)
    assert ((oof > 0.5) == y).mean() > 0.8
