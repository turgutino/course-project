import pytest

from routerkit.guard import check_calibration, require_calibration


def test_status_levels():
    tasks = ["a"] * 10 + ["b"] * 100 + ["c"] * 500
    rep = check_calibration(tasks)
    assert rep["a"][1] == "too-few" and rep["b"][1] == "rough-only" and rep["c"][1] == "ok"
    assert rep["b"][0] == 100


def test_require_raises_on_too_few():
    with pytest.raises(ValueError):
        require_calibration(["a"] * 10 + ["b"] * 100)


def test_require_passes_when_enough_for_rough():
    assert require_calibration(["b"] * 100)["b"][1] == "ok"      # without a guarantee size the rough limit is the only limit


def test_require_guarantee_level():
    with pytest.raises(ValueError):
        require_calibration(["b"] * 100, min_guarantee=400)


def test_bad_limits():
    with pytest.raises(ValueError):
        check_calibration(["a"], min_rough=500, min_guarantee=400)
