"""Cascade executor: runs one query through a cheap backend, scores the cheap answer, and escalates to the expensive backend when
the score is above the calibrated threshold. Backends are plugins (any callable with the Backend interface); no network code lives here.

Decision codes follow the evaluation scripts: 0 keep the cheap answer, 1 escalate after the cheap answer, 2 expensive model only.
"""
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

from .calibrate import Threshold


@dataclass
class Response:
    text: str
    cost: float
    features: Optional[dict] = None       # answer-side signals of the cheap model (token-probability features), if available


class Backend(Protocol):
    def __call__(self, query) -> Response: ...


@dataclass
class Outcome:
    answer: str
    decision: int
    cost: float
    score: Optional[float]


@dataclass
class Cascade:
    cheap: Backend
    expensive: Backend
    scorer: Callable[[object, Response], float]      # (query, cheap response) -> escalation score; higher = escalate sooner
    threshold: Threshold
    log: list = field(default_factory=list)

    def run(self, query) -> Outcome:
        if self.threshold.tau is None:               # calibration found no safe cheap region: expensive model only
            r = self.expensive(query)
            out = Outcome(r.text, 2, r.cost, None)
        else:
            c = self.cheap(query)
            s = float(self.scorer(query, c))
            if s > self.threshold.tau:
                e = self.expensive(query)
                out = Outcome(e.text, 1, c.cost + e.cost, s)
            else:
                out = Outcome(c.text, 0, c.cost, s)
        self.log.append(out)
        return out

    def summary(self):
        n = len(self.log)
        return {"queries": n, "total_cost": sum(o.cost for o in self.log),
                "escalated": sum(o.decision == 1 for o in self.log), "expensive_only": sum(o.decision == 2 for o in self.log)}
