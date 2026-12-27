"""Unified cost estimator combining model tokens, KV-cache switches, tool costs, and schema bloat.

Implements:
- BATS unified token + tool cost metric (arXiv:2511.17006)
- ShadowPrefill KV-cache thrashing penalty on mid-trajectory model switches (2026)
- Tool-schema prompt token overhead (arXiv:2605.26165)
- Optional tail-risk / CVaR cost inflation under high uncertainty
"""

from dataclasses import dataclass
from typing import Dict, Optional

from .types import Action, AgentState, ModelSpec, ToolSpec


@dataclass(frozen=True)
class CostBreakdown:
    """Decomposed cost estimate for a candidate joint action."""

    model_token_cost: float
    switch_penalty_cost: float
    schema_token_cost: float
    tool_execution_cost: float
    tail_risk_buffer: float

    @property
    def expected_cost(self) -> float:
        return (
            self.model_token_cost
            + self.switch_penalty_cost
            + self.schema_token_cost
            + self.tool_execution_cost
        )

    @property
    def risk_adjusted_cost(self) -> float:
        return self.expected_cost + self.tail_risk_buffer


class UnifiedCostEstimator:
    """Estimates unified cost C(a | s_t) with zero retraining on dynamic cost shifts."""

    def __init__(
        self,
        tool_cost_to_usd: float = 0.001,
        default_cache_hit_ratio: float = 0.70,
        tail_risk_weight: float = 0.25,
        cost_floor: float = 1e-6,
    ):
        if tool_cost_to_usd < 0:
            raise ValueError("tool_cost_to_usd must be non-negative")
        if not (0.0 <= default_cache_hit_ratio <= 1.0):
            raise ValueError("default_cache_hit_ratio must be in [0, 1]")
        self.tool_cost_to_usd = float(tool_cost_to_usd)
        self.default_cache_hit_ratio = float(default_cache_hit_ratio)
        self.tail_risk_weight = float(tail_risk_weight)
        self.cost_floor = float(cost_floor)

    def estimate(
        self,
        action: Action,
        state: AgentState,
        models: Dict[str, ModelSpec],
        tools: Dict[str, ToolSpec],
        exposed_schema_tokens: Optional[int] = None,
        action_uncertainty: float = 0.0,
    ) -> CostBreakdown:
        """Estimate decomposed and risk-adjusted cost for a candidate action."""
        if action.kind == "stop":
            return CostBreakdown(0.0, 0.0, 0.0, 0.0, 0.0)

        if action.model_name is None or action.model_name not in models:
            raise KeyError(f"Unknown model_name: {action.model_name}")
        model = models[action.model_name]

        prompt_tokens = max(state.history_tokens, 64)
        is_switch = state.current_model is not None and state.current_model != model.name
        cache_hit = 0.0 if is_switch else self.default_cache_hit_ratio

        uncached_tokens = prompt_tokens * (1.0 - cache_hit)
        cached_tokens = prompt_tokens * cache_hit
        base_input_cost = (
            uncached_tokens * model.input_price_per_1m
            + cached_tokens * model.effective_cached_price()
        ) / 1e6

        # Cold-prefill penalty relative to staying on the same model tier (ShadowPrefill)
        if is_switch:
            stay_input_cost = (
                prompt_tokens * (1.0 - self.default_cache_hit_ratio) * model.input_price_per_1m
                + prompt_tokens * self.default_cache_hit_ratio * model.effective_cached_price()
            ) / 1e6
            switch_penalty = max(0.0, base_input_cost - stay_input_cost) + model.switch_overhead_usd
            model_input_cost = stay_input_cost
        else:
            switch_penalty = 0.0
            model_input_cost = base_input_cost

        output_cost = (model.expected_output_tokens * model.output_price_per_1m) / 1e6
        model_token_cost = model_input_cost + output_cost

        tool_exec_cost = 0.0
        schema_tokens = 0
        if action.kind == "tool_call":
            if action.tool_name is None or action.tool_name not in tools:
                raise KeyError(f"Unknown tool_name: {action.tool_name}")
            tool = tools[action.tool_name]
            tool_exec_cost = float(tool.dynamic_cost) * self.tool_cost_to_usd
            schema_tokens = tool.schema_tokens if exposed_schema_tokens is None else exposed_schema_tokens
        elif exposed_schema_tokens is not None:
            schema_tokens = exposed_schema_tokens

        schema_cost = (schema_tokens * model.input_price_per_1m) / 1e6

        expected_total = model_token_cost + switch_penalty + schema_cost + tool_exec_cost
        # Tail-risk (CVaR-inspired) buffer grows with epistemic uncertainty & ETD (retry risk)
        risk_factor = max(0.0, action_uncertainty) + 0.5 * state.rolling_etd
        tail_buffer = self.tail_risk_weight * risk_factor * expected_total

        return CostBreakdown(
            model_token_cost=model_token_cost,
            switch_penalty_cost=switch_penalty,
            schema_token_cost=schema_cost,
            tool_execution_cost=tool_exec_cost,
            tail_risk_buffer=tail_buffer,
        )

    def safe_denominator(self, breakdown: CostBreakdown, use_tail_risk: bool = True) -> float:
        val = breakdown.risk_adjusted_cost if use_tail_risk else breakdown.expected_cost
        return max(val, self.cost_floor)
