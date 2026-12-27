"""Calibration-size guard. Thresholds do not transfer across task types (Q9); about 25 labelled queries per task type recalibrate a
threshold roughly (Q10), and a finite-sample guarantee needs about 400-800 queries to save more than a little (X16 / X17).
"""
from collections import Counter


def check_calibration(tasks, min_rough=25, min_guarantee=400):
    """Returns {task: (count, status)}: 'too-few' < min_rough <= 'rough-only' < min_guarantee <= 'ok'."""
    if min_rough > min_guarantee:
        raise ValueError("min_rough must not exceed min_guarantee")
    out = {}
    for t, n in sorted(Counter(map(str, tasks)).items()):
        out[t] = (n, "too-few" if n < min_rough else ("rough-only" if n < min_guarantee else "ok"))
    return out


def require_calibration(tasks, min_rough=25, min_guarantee=None):
    """Raises ValueError listing task types with too few queries (and, if min_guarantee is given, those below the guarantee size)."""
    rep = check_calibration(tasks, min_rough, min_guarantee if min_guarantee is not None else min_rough)
    bad = {t: n for t, (n, s) in rep.items() if s == "too-few" or (min_guarantee is not None and s != "ok")}
    if bad:
        raise ValueError(f"too few calibration queries for: {bad}")
    return rep
