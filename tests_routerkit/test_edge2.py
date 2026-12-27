import numpy as np
import pytest

from routerkit.calibrate import Threshold, choose_threshold
from routerkit.executor import Cascade, Response
from routerkit.guarantee import choose_guaranteed
from routerkit.policy import apply_threshold
from routerkit.signals import zscore_by_task


def _sample(n=800, seed=5):
    rng = np.random.default_rng(seed)
    wrong = rng.random(n) < 0.4
    score = wrong * 0.5 + rng.random(n) * 0.6
    s_c = (~wrong).astype(float)
    s_e = (rng.random(n) < 0.9).astype(float)
    return score, s_c, s_e, np.full(n, 0.02), np.full(n, 1.0)


def test_guarantee_rejects_unknown_rule():
    with pytest.raises(ValueError):
        choose_guaranteed(*_sample(), rule="magic")


def test_guarantee_rejects_empty_sample():
    with pytest.raises(ValueError):
        choose_guaranteed([], [], [], [], [])


def test_betting_is_not_cheaper_than_plain_on_calibration_sample():
    score, s_c, s_e, c_c, c_e = _sample()
    plain = choose_guaranteed(score, s_c, s_e, c_c, c_e, tol=0.05, rule="plain")
    bet = choose_guaranteed(score, s_c, s_e, c_c, c_e, tol=0.05, rule="betting")
    assert bet.train_cost >= plain.train_cost - 1e-12


def test_guaranteed_calibration_loss_within_tolerance():
    score, s_c, s_e, c_c, c_e = _sample()
    for rule in ("plain", "risk", "betting"):
        th = choose_guaranteed(score, s_c, s_e, c_c, c_e, tol=0.05, rule=rule)
        assert s_e.mean() - th.train_accuracy <= 0.05 + 1e-9


def test_zero_tolerance_keeps_accuracy():
    score, s_c, s_e, c_c, c_e = _sample()
    th = choose_threshold(score, s_c, s_e, c_c, c_e, tol=0.0)
    assert th.train_accuracy >= s_e.mean() - 1e-12


def test_apply_threshold_codes():
    s = np.array([0.1, 0.9])
    assert list(apply_threshold(s, Threshold(0.5, 0, 0))) == [0, 1]
    assert list(apply_threshold(s, Threshold(None, 0, 0))) == [2, 2]


def test_zscore_task_absent_from_fit_is_zero():
    cols = np.array([[1.0], [3.0], [10.0]])
    tasks = np.array(["a", "a", "b"])
    Z = zscore_by_task(cols, tasks, fit_idx=[0, 1])
    assert Z[2, 0] == 0.0


def test_executor_log_and_summary():
    c = Cascade(lambda q: Response("c", 0.1), lambda q: Response("e", 1.0), scorer=lambda q, r: q, threshold=Threshold(0.5, 0, 0))
    for q in (0.1, 0.9, 0.2):
        c.run(q)
    s = c.summary()
    assert s["queries"] == 3 and s["escalated"] == 1 and s["expensive_only"] == 0 and abs(s["total_cost"] - 1.3) < 1e-9
