import numpy as np
import pytest

from routerkit.bounds import betting_ucb
from routerkit.guarantee_fs import candidate_thresholds, choose_valid


def _sample(n=800, seed=11):
    rng = np.random.default_rng(seed)
    wrong = rng.random(n) < 0.35
    score = np.clip(0.30 * wrong + rng.normal(0.35, 0.2, n), 0, 1)
    s_c = (~wrong).astype(float)
    s_e = (rng.random(n) < np.where(wrong, 0.75, 0.97)).astype(float)
    return score, s_c, s_e, np.full(n, 0.03), rng.uniform(0.5, 1.5, n)


def test_unknown_rule_rejected():
    with pytest.raises(ValueError):
        choose_valid(*_sample(), rule="magic")


def test_empty_sample_rejected():
    with pytest.raises(ValueError):
        choose_valid([], [], [], [], [])


def test_chosen_threshold_is_admitted_by_the_bound():
    score, s_c, s_e, c_c, c_e = _sample()
    th = choose_valid(score, s_c, s_e, c_c, c_e, tol=0.05, delta=0.1, rule="fixed-sequence")
    assert th.tau is not None
    e = score > th.tau
    assert betting_ucb(s_e - np.where(e, s_e, s_c), 0.1) <= 0.05


def test_union_never_saves_more_than_fixed_sequence():
    score, s_c, s_e, c_c, c_e = _sample()
    fs = choose_valid(score, s_c, s_e, c_c, c_e, tol=0.05, rule="fixed-sequence")
    un = choose_valid(score, s_c, s_e, c_c, c_e, tol=0.05, rule="union")
    assert un.train_cost >= fs.train_cost - 1e-12


def test_unreachable_target_falls_back_to_expensive_only():
    score, s_c, s_e, c_c, c_e = _sample(n=30)
    th = choose_valid(score, s_c, s_e, c_c, c_e, tol=0.0)
    assert th.tau is None


def test_candidates_start_at_minus_inf_and_ascend():
    c = candidate_thresholds(np.random.default_rng(0).random(500))
    assert c[0] == -np.inf and np.all(np.diff(c[1:]) > 0) and len(c) <= 61
