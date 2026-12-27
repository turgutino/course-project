"""Episode-level finite-sample risk control for agent scheduling policies.

Why episode-level (not step-level):
- 'Conformity Breaks Conformal Prediction' (Sep 2026) proves that interactive
  multi-step generation induces score-mechanism shifts that break step-level
  exchangeability.
- By evaluating per-episode accuracy loss d_i = I(ref succeeds) - I(policy succeeds)
  in {-1, 0, +1} across i.i.d. calibration tasks and reusing routerkit's plug-in
  betting bound (Waudby-Smith & Ramdas) with fixed random permutation, the
  finite-sample guarantee remains statistically valid.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..bounds_plugin import betting_ucb_plugin


@dataclass(frozen=True)
class EpisodeGuaranteeResult:
    """Result of fixed-sequence episode-level policy certification."""

    selected_index: Optional[int]
    selected_label: str
    ucb_loss: float
    empirical_loss: float
    mean_cost: float
    n_calibration: int
    certified: bool


def episode_loss_ucb(
    ref_success: Sequence[float],
    policy_success: Sequence[float],
    delta: float = 0.1,
    order_seed: int = 0,
) -> float:
    """Compute a valid finite-sample upper confidence bound on E[ref_success - policy_success]."""
    ref = np.asarray(ref_success, dtype=float)
    pol = np.asarray(policy_success, dtype=float)
    if len(ref) == 0 or len(ref) != len(pol):
        raise ValueError("ref_success and policy_success must be non-empty and equal length")
    d = np.clip(ref - pol, -1.0, 1.0)
    perm = np.random.default_rng(order_seed).permutation(len(d))
    return float(betting_ucb_plugin(d[perm], delta=delta))


def certify_episode_policy(
    candidates: Sequence[Tuple[str, Sequence[float], Sequence[float]]],
    ref_success: Sequence[float],
    tol: float = 0.05,
    delta: float = 0.1,
    order_seed: int = 0,
) -> EpisodeGuaranteeResult:
    """Fixed-sequence certification over candidate policies ordered from safest to cheapest.

    Each candidate is (label, episode_success_array, episode_cost_array).
    Walks the ordered list and stops at the first candidate whose betting UCB exceeds `tol`
    (fixed-sequence testing preserves family-wise error rate <= delta without a union bound).
    Falls back to the reference policy if even the safest candidate is not certifiable.
    """
    ref = np.asarray(ref_success, dtype=float)
    n = len(ref)
    if n == 0:
        raise ValueError("empty calibration set")
    perm = np.random.default_rng(order_seed).permutation(n)

    best: Optional[EpisodeGuaranteeResult] = None
    for idx, (label, pol_succ, pol_cost) in enumerate(candidates):
        succ = np.asarray(pol_succ, dtype=float)
        cost = np.asarray(pol_cost, dtype=float)
        if len(succ) != n or len(cost) != n:
            raise ValueError(f"candidate '{label}' length mismatch with ref_success")
        d = np.clip(ref - succ, -1.0, 1.0)
        ucb = float(betting_ucb_plugin(d[perm], delta=delta))
        if ucb > tol:
            break
        res = EpisodeGuaranteeResult(
            selected_index=idx,
            selected_label=label,
            ucb_loss=ucb,
            empirical_loss=float(np.mean(d)),
            mean_cost=float(np.mean(cost)),
            n_calibration=n,
            certified=True,
        )
        if best is None or res.mean_cost < best.mean_cost:
            best = res

    if best is None:
        return EpisodeGuaranteeResult(
            selected_index=None,
            selected_label="reference_fallback",
            ucb_loss=0.0,
            empirical_loss=0.0,
            mean_cost=float("inf"),
            n_calibration=n,
            certified=False,
        )
    return best
