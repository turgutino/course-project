"""High-level decision models and baselines for joint (model, tool / stop) agent scheduling.

Includes:
- DMLite: decoupled, uncertainty-calibrated, budget-conditioned High-Level Decision Model
  combining targeted logprob UQ, Rolling ETD escalation, Bayesian Beta-Binomial tool
  reliability, KV-cache & schema-aware unified cost, CVaR tail-risk buffer, and
  policy-aware calibration.
- SkillOrchestraBaseline (arXiv:2602.19672): linear Competence - lambda * Cost baseline.
- CostUnawareBaseline, AlwaysFrontierBaseline, AlwaysCheapBaseline, GreedyToolBaseline.
"""

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .cost_model import CostBreakdown, UnifiedCostEstimator
from .types import Action, AgentState, EpisodeRecord, ModelSpec, ToolSpec
from .uncertainty import BetaBinomialToolTracker, PolicyAwareCalibrator


@dataclass(frozen=True)
class DecisionOutput:
    """Output of a high-level decision model at step t."""

    action: Action
    predicted_gain: float
    predicted_confidence: float
    calibrated_confidence: float
    cost_breakdown: CostBreakdown
    score: float
    n_candidates: int


def admissible_tools(state: AgentState, tools: Dict[str, ToolSpec]) -> List[ToolSpec]:
    """Return tools whose input prerequisites are satisfied and whose output is new."""
    out: List[ToolSpec] = []
    for tool in tools.values():
        if tool.output_type in state.available_types:
            continue
        if set(tool.input_types).issubset(state.available_types):
            out.append(tool)
    return out


def goal_reached(state: AgentState) -> bool:
    return bool(state.target_types) and state.target_types.issubset(state.available_types)


def _tool_progress_value(tool: ToolSpec, state: AgentState) -> float:
    """Estimate marginal progress toward target_types proportional to atomic steps skipped."""
    span = float(max(1, tool.step_span))
    if tool.output_type in state.target_types:
        return span * 1.2
    return span


class BaseDecisionModel(ABC):
    """Unified interface for all agent scheduling decision models and baselines."""

    name: str = "base"

    @abstractmethod
    def select_action(
        self,
        state: AgentState,
        models: Dict[str, ModelSpec],
        tools: Dict[str, ToolSpec],
        tracker: BetaBinomialToolTracker,
    ) -> DecisionOutput:
        raise NotImplementedError


class DMLite(BaseDecisionModel):
    """Decoupled, uncertainty-calibrated, cost-aware High-Level Decision Model."""

    name = "dm_lite"

    def __init__(
        self,
        cost_estimator: Optional[UnifiedCostEstimator] = None,
        calibrator: Optional[PolicyAwareCalibrator] = None,
        uncertainty_z: float = 0.75,
        etd_escalation_threshold: float = 0.25,
        min_confidence: float = 0.0,
        min_non_idempotent_conf: float = 0.75,
        stop_utility_threshold: float = 0.0,
        use_tail_risk: bool = True,
    ):
        self.cost_estimator = cost_estimator or UnifiedCostEstimator()
        self.calibrator = calibrator or PolicyAwareCalibrator()
        self.uncertainty_z = float(uncertainty_z)
        self.etd_escalation_threshold = float(etd_escalation_threshold)
        self.min_confidence = float(min_confidence)
        self.min_non_idempotent_conf = float(min_non_idempotent_conf)
        self.stop_utility_threshold = float(stop_utility_threshold)
        self.use_tail_risk = bool(use_tail_risk)
        # Empirical competence table keyed by (model_name, task_type, is_composite)
        self._competence: Dict[Tuple[str, str, bool], float] = {}

    def fit(self, episodes: Iterable[EpisodeRecord]) -> "DMLite":
        """Learn empirical model-tool competence and policy-aware calibration from trajectories."""
        counts: Dict[Tuple[str, str, bool], List[float]] = defaultdict(list)
        raw_scores: List[float] = []
        outcomes: List[float] = []
        routes: List[str] = []

        for ep in episodes:
            for s in ep.steps:
                if s.action.kind != "tool_call" or s.action.model_name is None:
                    continue
                is_comp = bool(s.action.tool_name and ("Composite" in s.action.tool_name or "_to_" in s.action.tool_name))
                key = (s.action.model_name, ep.task_type, is_comp)
                counts[key].append(1.0 if s.made_progress else 0.0)
                raw_scores.append(s.predicted_confidence)
                outcomes.append(1.0 if ep.task_success else 0.0)
                routes.append(f"{s.action.model_name}:{ep.task_type}")

        for key, vals in counts.items():
            # Laplace-smoothed empirical competence
            self._competence[key] = float((sum(vals) + 1.0) / (len(vals) + 2.0))

        if len(raw_scores) >= 10:
            self.calibrator.fit(raw_scores, outcomes, routes)
        return self

    def _model_competence(self, model: ModelSpec, state: AgentState, tool: ToolSpec) -> float:
        base = self._competence.get(
            (model.name, state.task_type, tool.is_composite),
            model.prior_competence - (0.08 if (tool.is_composite and model.tier == 0) else 0.0),
        )
        # Rolling ETD penalty (TFAS 2026): weak models degrade faster under error-polluted context
        if state.rolling_etd > self.etd_escalation_threshold and model.tier == 0:
            base *= max(0.25, 1.0 - 1.5 * (state.rolling_etd - self.etd_escalation_threshold))
        return float(np.clip(base, 0.05, 0.99))

    def select_action(
        self,
        state: AgentState,
        models: Dict[str, ModelSpec],
        tools: Dict[str, ToolSpec],
        tracker: BetaBinomialToolTracker,
    ) -> DecisionOutput:
        if goal_reached(state) or state.step_idx >= state.max_steps:
            return DecisionOutput(
                action=Action(kind="stop"),
                predicted_gain=0.0,
                predicted_confidence=1.0,
                calibrated_confidence=1.0,
                cost_breakdown=CostBreakdown(0.0, 0.0, 0.0, 0.0, 0.0),
                score=0.0,
                n_candidates=0,
            )

        candidates = admissible_tools(state, tools)
        if not candidates:
            return DecisionOutput(
                action=Action(kind="stop"),
                predicted_gain=0.0,
                predicted_confidence=0.0,
                calibrated_confidence=0.0,
                cost_breakdown=CostBreakdown(0.0, 0.0, 0.0, 0.0, 0.0),
                score=0.0,
                n_candidates=0,
            )

        # Budget-conditioned cost exponent: tighter remaining budget -> stronger cost aversion
        cost_power = 1.0 + 0.5 * (1.0 - state.budget_ratio)
        max_tier = max(m.tier for m in models.values())

        best_out: Optional[DecisionOutput] = None
        evaluated = 0
        for model in models.values():
            for tool in candidates:
                if tool.name in state.failed_tools:
                    continue
                p_tool_lcb = tracker.reliability_lcb(tool.name, z=self.uncertainty_z)
                if p_tool_lcb <= 0.0:
                    continue
                p_model = self._model_competence(model, state, tool)
                raw_conf = float(np.clip(p_model * p_tool_lcb, 0.0, 1.0))
                cal_conf = self.calibrator.predict(raw_conf, route=f"{model.name}:{state.task_type}")

                # Monotonic confidence floor for smooth Pareto control (fallback to max_tier)
                if self.min_confidence > 0.0 and raw_conf < self.min_confidence and model.tier < max_tier:
                    continue

                # Safety guard for irreversible (non-idempotent) tools
                if not tool.is_idempotent and cal_conf < self.min_non_idempotent_conf and model.tier < max_tier:
                    continue

                epistemic_unc = tracker.reliability_std(tool.name) + (1.0 - cal_conf) * 0.25
                action = Action(kind="tool_call", model_name=model.name, tool_name=tool.name)
                cb = self.cost_estimator.estimate(
                    action=action,
                    state=state,
                    models=models,
                    tools=tools,
                    action_uncertainty=epistemic_unc,
                )
                if state.remaining_budget > 0 and cb.expected_cost > state.remaining_budget * 1.25:
                    continue

                gain = _tool_progress_value(tool, state) * cal_conf
                denom = self.cost_estimator.safe_denominator(cb, use_tail_risk=self.use_tail_risk)
                score = gain / (denom ** cost_power)
                evaluated += 1

                if best_out is None or score > best_out.score:
                    best_out = DecisionOutput(
                        action=action,
                        predicted_gain=gain,
                        predicted_confidence=raw_conf,
                        calibrated_confidence=cal_conf,
                        cost_breakdown=cb,
                        score=score,
                        n_candidates=0,
                    )

        if best_out is None or best_out.score < self.stop_utility_threshold:
            return DecisionOutput(
                action=Action(kind="stop"),
                predicted_gain=0.0,
                predicted_confidence=0.0,
                calibrated_confidence=0.0,
                cost_breakdown=CostBreakdown(0.0, 0.0, 0.0, 0.0, 0.0),
                score=0.0,
                n_candidates=evaluated,
            )

        return DecisionOutput(
            action=best_out.action,
            predicted_gain=best_out.predicted_gain,
            predicted_confidence=best_out.predicted_confidence,
            calibrated_confidence=best_out.calibrated_confidence,
            cost_breakdown=best_out.cost_breakdown,
            score=best_out.score,
            n_candidates=evaluated,
        )


class SkillOrchestraBaseline(BaseDecisionModel):
    """Non-RL linear skill-handbook baseline (SkillOrchestra, arXiv:2602.19672)."""

    name = "skill_orchestra"

    def __init__(self, lam: float = 5.0, cost_estimator: Optional[UnifiedCostEstimator] = None):
        self.lam = float(lam)
        self.cost_estimator = cost_estimator or UnifiedCostEstimator(tail_risk_weight=0.0)
        self._skill_comp: Dict[Tuple[str, str], float] = {}

    def fit(self, episodes: Iterable[EpisodeRecord]) -> "SkillOrchestraBaseline":
        counts: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        for ep in episodes:
            for s in ep.steps:
                if s.action.model_name is not None:
                    counts[(s.action.model_name, ep.task_type)].append(1.0 if s.made_progress else 0.0)
        for key, vals in counts.items():
            self._skill_comp[key] = float((sum(vals) + 1.0) / (len(vals) + 2.0))
        return self

    def select_action(
        self,
        state: AgentState,
        models: Dict[str, ModelSpec],
        tools: Dict[str, ToolSpec],
        tracker: BetaBinomialToolTracker,
    ) -> DecisionOutput:
        if goal_reached(state) or state.step_idx >= state.max_steps:
            return DecisionOutput(Action("stop"), 0.0, 1.0, 1.0, CostBreakdown(0, 0, 0, 0, 0), 0.0, 0)

        candidates = [t for t in admissible_tools(state, tools) if t.name not in state.failed_tools]
        if not candidates:
            return DecisionOutput(Action("stop"), 0.0, 0.0, 0.0, CostBreakdown(0, 0, 0, 0, 0), 0.0, 0)

        best: Optional[DecisionOutput] = None
        for m in models.values():
            comp = self._skill_comp.get((m.name, state.task_type), m.prior_competence)
            for t in candidates:
                action = Action("tool_call", m.name, t.name)
                cb = self.cost_estimator.estimate(action, state, models, tools, action_uncertainty=0.0)
                score = comp * _tool_progress_value(t, state) - self.lam * cb.expected_cost
                if best is None or score > best.score:
                    best = DecisionOutput(action, comp, comp, comp, cb, score, len(candidates) * len(models))
        assert best is not None
        return best


class _FixedTierBaseline(BaseDecisionModel):
    """Helper for always-frontier, always-cheap, cost-unaware, and greedy baselines."""

    def __init__(self, mode: str, cost_estimator: Optional[UnifiedCostEstimator] = None):
        self.mode = mode
        self.name = mode
        self.cost_estimator = cost_estimator or UnifiedCostEstimator(tail_risk_weight=0.0)

    def select_action(
        self,
        state: AgentState,
        models: Dict[str, ModelSpec],
        tools: Dict[str, ToolSpec],
        tracker: BetaBinomialToolTracker,
    ) -> DecisionOutput:
        if goal_reached(state) or state.step_idx >= state.max_steps:
            return DecisionOutput(Action("stop"), 0.0, 1.0, 1.0, CostBreakdown(0, 0, 0, 0, 0), 0.0, 0)

        candidates = [t for t in admissible_tools(state, tools) if t.name not in state.failed_tools]
        if not candidates:
            return DecisionOutput(Action("stop"), 0.0, 0.0, 0.0, CostBreakdown(0, 0, 0, 0, 0), 0.0, 0)

        sorted_models = sorted(models.values(), key=lambda m: m.tier)
        if self.mode == "always_cheap":
            model = sorted_models[0]
            tool = min(candidates, key=lambda t: t.dynamic_cost)
        elif self.mode == "always_frontier":
            model = sorted_models[-1]
            tool = min(candidates, key=lambda t: t.dynamic_cost)
        elif self.mode == "cost_unaware":
            model = sorted_models[-1]
            tool = max(candidates, key=lambda t: _tool_progress_value(t, state))
        elif self.mode == "greedy_tool":
            model = sorted_models[len(sorted_models) // 2]
            tool = min(candidates, key=lambda t: t.dynamic_cost)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        action = Action("tool_call", model.name, tool.name)
        cb = self.cost_estimator.estimate(action, state, models, tools, action_uncertainty=0.0)
        return DecisionOutput(
            action=action,
            predicted_gain=_tool_progress_value(tool, state) * model.prior_competence,
            predicted_confidence=model.prior_competence,
            calibrated_confidence=model.prior_competence,
            cost_breakdown=cb,
            score=-cb.expected_cost if self.mode != "cost_unaware" else _tool_progress_value(tool, state),
            n_candidates=len(candidates),
        )


class AlwaysFrontierBaseline(_FixedTierBaseline):
    def __init__(self, cost_estimator: Optional[UnifiedCostEstimator] = None):
        super().__init__("always_frontier", cost_estimator)


class AlwaysCheapBaseline(_FixedTierBaseline):
    def __init__(self, cost_estimator: Optional[UnifiedCostEstimator] = None):
        super().__init__("always_cheap", cost_estimator)


class CostUnawareBaseline(_FixedTierBaseline):
    def __init__(self, cost_estimator: Optional[UnifiedCostEstimator] = None):
        super().__init__("cost_unaware", cost_estimator)


class GreedyToolBaseline(_FixedTierBaseline):
    def __init__(self, cost_estimator: Optional[UnifiedCostEstimator] = None):
        super().__init__("greedy_tool", cost_estimator)


def extract_graph_free_tool_features(
    tool: ToolSpec,
    admissible: List[ToolSpec],
    state: AgentState,
    tracker: BetaBinomialToolTracker,
) -> np.ndarray:
    """Extract 10 strictly local, graph-free features for a candidate tool (ZERO lookahead/Dijkstra).

    Works in any tool-calling environment where only currently admissible tools and their
    immediate costs/spans/reliability posteriors are observable.
    """
    eff_costs = []
    eff_cps = []
    for t in admissible:
        rel = max(tracker.reliability_lcb(t.name, z=0.5), 0.05)
        ec = float(t.dynamic_cost) / rel
        eff_costs.append(ec)
        eff_cps.append(ec / float(max(1, t.step_span)))

    rel_t = max(tracker.reliability_lcb(tool.name, z=0.5), 0.05)
    ec_t = float(tool.dynamic_cost) / rel_t
    cps_t = ec_t / float(max(1, tool.step_span))

    min_ec = min(eff_costs) if eff_costs else max(ec_t, 1e-6)
    med_ec = float(np.median(eff_costs)) if eff_costs else max(ec_t, 1e-6)
    min_cps = min(eff_cps) if eff_cps else max(cps_t, 1e-6)
    med_cps = float(np.median(eff_cps)) if eff_cps else max(cps_t, 1e-6)

    n_adm = max(1, len(admissible))
    rank_pct = sum(1 for v in eff_cps if v < cps_t - 1e-9) / max(1, n_adm - 1) if n_adm > 1 else 0.0

    return np.array(
        [
            ec_t / max(min_ec, 1e-6),
            ec_t / max(med_ec, 1e-6),
            cps_t / max(min_cps, 1e-6),
            cps_t / max(med_cps, 1e-6),
            1.0 if tool.is_composite else 0.0,
            1.0 if tool.output_type in state.target_types else 0.0,
            float(max(1, tool.step_span)),
            float(n_adm),
            rel_t,
            rank_pct,
        ],
        dtype=float,
    )


class GraphFreeToolRegretModel:
    """Learned graph-free estimator of P(proposed tool is economically suboptimal | local features).

    Trained strictly offline on disjoint training episodes; performs ZERO graph search / Dijkstra
    at inference time.
    """

    def __init__(self, random_state: int = 42):
        self.clf = HistGradientBoostingClassifier(
            max_depth=4,
            max_iter=80,
            learning_rate=0.08,
            random_state=random_state,
        )
        self._fitted = False

    def fit(self, X: np.ndarray, y_suboptimal: np.ndarray) -> "GraphFreeToolRegretModel":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y_suboptimal, dtype=int)
        if len(X) == 0:
            raise ValueError("empty training matrix for GraphFreeToolRegretModel")
        self.clf.fit(X, y)
        self._fitted = True
        return self

    def predict_suboptimal_prob(
        self,
        tool: ToolSpec,
        admissible: List[ToolSpec],
        state: AgentState,
        tracker: BetaBinomialToolTracker,
    ) -> float:
        if not self._fitted:
            raise RuntimeError("GraphFreeToolRegretModel must be fitted before prediction")
        feat = extract_graph_free_tool_features(tool, admissible, state, tracker)[None, :]
        return float(self.clf.predict_proba(feat)[0, 1])

    def pick_best_tool(
        self,
        admissible: List[ToolSpec],
        state: AgentState,
        tracker: BetaBinomialToolTracker,
    ) -> Optional[ToolSpec]:
        if not admissible:
            return None
        if not self._fitted:
            raise RuntimeError("GraphFreeToolRegretModel must be fitted before prediction")
        feats = np.vstack([extract_graph_free_tool_features(t, admissible, state, tracker) for t in admissible])
        probs_sub = self.clf.predict_proba(feats)[:, 1]
        best_idx = int(np.argmin(probs_sub))
        return admissible[best_idx]
