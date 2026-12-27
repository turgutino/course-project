import numpy as np

from routerkit.calibrate import Threshold
from routerkit.executor import Cascade, Response


class Fake:
    def __init__(self, text, cost):
        self.text, self.cost, self.calls = text, cost, 0

    def __call__(self, query):
        self.calls += 1
        return Response(f"{self.text}:{query}", self.cost)


def _cascade(tau):
    cheap, exp = Fake("cheap", 0.01), Fake("exp", 1.0)
    return Cascade(cheap, exp, scorer=lambda q, r: float(q), threshold=Threshold(tau, 0.0, 0.0)), cheap, exp


def test_cheap_kept_below_threshold():
    c, cheap, exp = _cascade(0.5)
    o = c.run(0.2)
    assert o.decision == 0 and o.answer.startswith("cheap") and exp.calls == 0 and abs(o.cost - 0.01) < 1e-12


def test_escalates_above_threshold_and_pays_both():
    c, cheap, exp = _cascade(0.5)
    o = c.run(0.9)
    assert o.decision == 1 and o.answer.startswith("exp") and cheap.calls == 1 and exp.calls == 1 and abs(o.cost - 1.01) < 1e-12


def test_expensive_only_fallback_never_calls_cheap():
    c, cheap, exp = _cascade(None)
    o = c.run(0.0)
    assert o.decision == 2 and cheap.calls == 0 and exp.calls == 1 and abs(o.cost - 1.0) < 1e-12


def test_replay_equals_vectorised_formula():
    rng = np.random.default_rng(3)
    n = 500
    score = rng.random(n)
    s_c, s_e = (rng.random(n) < 0.6).astype(float), (rng.random(n) < 0.85).astype(float)
    c_c, c_e = rng.random(n) * 0.02, rng.random(n) * 1.0 + 0.1
    tau = 0.6
    # queries are row indices; backends replay the recorded correctness (as text) and cost
    cheap = lambda i: Response(f"{s_c[i]}", c_c[i])
    exp = lambda i: Response(f"{s_e[i]}", c_e[i])
    casc = Cascade(cheap, exp, scorer=lambda i, r: score[i], threshold=Threshold(tau, 0.0, 0.0))
    outs = [casc.run(i) for i in range(n)]
    esc = (score > tau)
    assert np.allclose(sum(o.cost for o in outs), (c_c + np.where(esc, c_e, 0)).sum())
    assert np.allclose(np.mean([float(o.answer) for o in outs]), np.where(esc, s_e, s_c).mean())
    assert casc.summary()["escalated"] == int(esc.sum())
