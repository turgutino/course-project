"""Uncertainty quantification, Bayesian tool reliability, policy-aware calibration, and TC-ECE.

Implements:
- Targeted semantic-token logprob UQ for function calling (arXiv:2604.22985)
- Bayesian Beta-Binomial tool reliability tracker with exponential forgetting
  (Bayesian-Agent 2026; arXiv:2606.07846)
- Rolling Error Token Density (ETD) (TFAS 2026)
- Policy-aware quantile-stratified isotonic calibration (StartLux-Decision Sec. 5.5)
- Trajectory-Checkpoint ECE (TC-ECE) (arXiv:2609.07395)
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression

from .types import EpisodeRecord, StepRecord


def semantic_token_logprob_uq(
    logprobs: Sequence[float],
    semantic_mask: Sequence[bool],
) -> Dict[str, float]:
    """Compute function-call UQ restricted strictly to semantically meaningful tokens.

    Excludes JSON boilerplate syntax tokens (e.g. '{', '"name":', '}') per arXiv:2604.22985.
    """
    lp = np.asarray(logprobs, dtype=float)
    mask = np.asarray(semantic_mask, dtype=bool)
    if len(lp) != len(mask):
        raise ValueError("logprobs and semantic_mask must have the same length")
    if len(lp) == 0 or not np.any(mask):
        return {
            "mean_logprob": -1.0,
            "min_logprob": -1.0,
            "confidence": float(np.exp(-1.0)),
            "n_semantic_tokens": 0.0,
        }
    sel = lp[mask]
    mean_lp = float(np.mean(sel))
    min_lp = float(np.min(sel))
    conf = float(np.clip(np.exp(mean_lp), 0.0, 1.0))
    return {
        "mean_logprob": mean_lp,
        "min_logprob": min_lp,
        "confidence": conf,
        "n_semantic_tokens": float(len(sel)),
    }


def compute_rolling_etd(steps: Sequence[StepRecord], total_context_tokens: int) -> float:
    """Compute rolling Error Token Density across an agent trajectory (TFAS 2026)."""
    err_tokens = sum(max(0, s.error_tokens_added) for s in steps)
    return float(min(1.0, max(0.0, err_tokens / max(total_context_tokens, 1))))


class BetaBinomialToolTracker:
    """Tracks per-tool reliability posteriors with exponential forgetting for dynamic shifts."""

    def __init__(self, alpha0: float = 2.0, beta0: float = 0.5, forgetting: float = 0.90):
        if alpha0 <= 0 or beta0 <= 0:
            raise ValueError("alpha0 and beta0 must be positive")
        if not (0.0 < forgetting <= 1.0):
            raise ValueError("forgetting must be in (0, 1]")
        self.alpha0 = float(alpha0)
        self.beta0 = float(beta0)
        self.forgetting = float(forgetting)
        self._alpha: Dict[str, float] = {}
        self._beta: Dict[str, float] = {}
        self._banned: set = set()

    def _ensure(self, tool_name: str) -> None:
        if tool_name not in self._alpha:
            self._alpha[tool_name] = self.alpha0
            self._beta[tool_name] = self.beta0

    def update(self, tool_name: str, succeeded: bool, banned_observed: bool = False) -> None:
        self._ensure(tool_name)
        if banned_observed:
            self._banned.add(tool_name)
            return
        # Exponential forgetting keeps the posterior responsive to non-stationary shifts
        self._alpha[tool_name] = self.forgetting * self._alpha[tool_name] + (1.0 if succeeded else 0.0)
        self._beta[tool_name] = self.forgetting * self._beta[tool_name] + (0.0 if succeeded else 1.0)

    def clear_ban(self, tool_name: str) -> None:
        self._banned.discard(tool_name)

    def reliability_mean(self, tool_name: str) -> float:
        if tool_name in self._banned:
            return 0.0
        self._ensure(tool_name)
        a, b = self._alpha[tool_name], self._beta[tool_name]
        return float(a / (a + b))

    def reliability_std(self, tool_name: str) -> float:
        if tool_name in self._banned:
            return 0.0
        self._ensure(tool_name)
        a, b = self._alpha[tool_name], self._beta[tool_name]
        s = a + b
        return float(np.sqrt((a * b) / (s * s * (s + 1.0))))

    def reliability_lcb(self, tool_name: str, z: float = 1.0) -> float:
        """Conservative lower confidence bound on P(tool works)."""
        return float(max(0.0, self.reliability_mean(tool_name) - z * self.reliability_std(tool_name)))


class PolicyAwareCalibrator:
    """Per-route isotonic calibration addressing policy-induced miscalibration (StartLux Sec. 5.5)."""

    def __init__(self, min_samples_per_route: int = 15):
        self.min_samples_per_route = int(min_samples_per_route)
        self._route_models: Dict[str, IsotonicRegression] = {}
        self._global_model: Optional[IsotonicRegression] = None

    def fit(self, raw_scores: Sequence[float], outcomes: Sequence[float], routes: Sequence[str]) -> "PolicyAwareCalibrator":
        x = np.asarray(raw_scores, dtype=float)
        y = np.asarray(outcomes, dtype=float)
        r = np.asarray(routes, dtype=object)
        if len(x) == 0:
            raise ValueError("empty calibration set")
        if not (len(x) == len(y) == len(r)):
            raise ValueError("raw_scores, outcomes, and routes must have equal length")

        self._global_model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self._global_model.fit(x, y)

        self._route_models = {}
        for route in sorted(set(r.tolist())):
            idx = r == route
            if int(np.sum(idx)) >= self.min_samples_per_route:
                iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                iso.fit(x[idx], y[idx])
                self._route_models[str(route)] = iso
        return self

    def predict(self, raw_score: float, route: str) -> float:
        if self._global_model is None:
            return float(np.clip(raw_score, 0.0, 1.0))
        model = self._route_models.get(str(route), self._global_model)
        return float(model.predict([float(raw_score)])[0])


def _ece_1d(conf: np.ndarray, outcome: np.ndarray, n_bins: int = 10) -> float:
    if len(conf) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(conf[mask])) - float(np.mean(outcome[mask])))
    return float(ece)


def compute_tc_ece(
    episodes: Iterable[EpisodeRecord],
    n_bins: int = 10,
    use_calibrated: bool = True,
) -> Dict[str, float]:
    """Compute Trajectory-Checkpoint ECE (arXiv:2609.07395) and early-vs-late bias.

    Evaluates how well step-level predicted confidence tracks eventual episode success
    across normalized trajectory checkpoints (early <= 50% vs late > 50%).
    """
    all_conf: List[float] = []
    all_out: List[float] = []
    early_gaps: List[float] = []
    late_gaps: List[float] = []

    for ep in episodes:
        if not ep.steps:
            continue
        y = 1.0 if ep.task_success else 0.0
        L = len(ep.steps)
        for idx, s in enumerate(ep.steps):
            c = float(s.calibrated_confidence if use_calibrated else s.predicted_confidence)
            c = float(np.clip(c, 0.0, 1.0))
            all_conf.append(c)
            all_out.append(y)
            progress = (idx + 1) / L
            if progress <= 0.5:
                early_gaps.append(c - y)
            else:
                late_gaps.append(c - y)

    conf_arr = np.asarray(all_conf, dtype=float)
    out_arr = np.asarray(all_out, dtype=float)
    return {
        "tc_ece": _ece_1d(conf_arr, out_arr, n_bins=n_bins),
        "early_signed_gap": float(np.mean(early_gaps)) if early_gaps else 0.0,
        "late_signed_gap": float(np.mean(late_gaps)) if late_gaps else 0.0,
        "n_checkpoints": float(len(all_conf)),
    }
