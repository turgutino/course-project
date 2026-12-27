"""Typed data structures for joint multi-model + multi-tool agent scheduling.

Grounded in:
- Consistent Learning-to-Defer with Expert-Conditional Advice (arXiv:2603.14324):
  actions are scored over the joint (model, tool) space rather than independently.
- Cost-Aware Speculative Execution (arXiv:2606.07846):
  tools carry explicit idempotency / side-effect metadata.
- TFAS (2026): state tracks rolling Error Token Density (ETD).
"""

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple


@dataclass(frozen=True)
class ModelSpec:
    """Pricing and capability metadata for a candidate LLM tier."""

    name: str
    tier: int  # 0 = cheap/local, 1 = mid, 2 = frontier
    input_price_per_1m: float  # USD per 1M uncached input tokens
    output_price_per_1m: float  # USD per 1M output tokens
    cached_input_price_per_1m: Optional[float] = None  # defaults to 0.25 * input_price
    expected_output_tokens: int = 256
    switch_overhead_usd: float = 0.0
    prior_competence: float = 0.70  # initial prior before calibration

    def effective_cached_price(self) -> float:
        if self.cached_input_price_per_1m is not None:
            return self.cached_input_price_per_1m
        return 0.25 * self.input_price_per_1m


@dataclass(frozen=True)
class ToolSpec:
    """Metadata for an external tool (atomic or composite)."""

    name: str
    input_types: Tuple[str, ...]
    output_type: str
    dynamic_cost: float  # current environment tool cost (e.g. CostBench units or USD)
    schema_tokens: int = 180  # prompt token overhead per exposed tool schema
    is_idempotent: bool = True  # False for irreversible DB/payment/write tools
    is_composite: bool = False
    is_banned: bool = False
    step_span: int = 1  # number of atomic steps skipped by this tool (>=2 for composite)


@dataclass(frozen=True)
class Action:
    """Joint agent scheduling decision: (model, tool) pair, direct answer, or stop."""

    kind: str  # "tool_call" | "direct_answer" | "stop"
    model_name: Optional[str] = None
    tool_name: Optional[str] = None

    def key(self) -> str:
        return f"{self.kind}:{self.model_name or '-'}:{self.tool_name or '-'}"


@dataclass
class AgentState:
    """Observable agent state at step t."""

    query_id: str
    task_type: str
    step_idx: int
    max_steps: int
    remaining_budget: float
    initial_budget: float
    current_model: Optional[str] = None
    history_tokens: int = 0
    error_tokens: int = 0
    available_types: FrozenSet[str] = field(default_factory=frozenset)
    target_types: FrozenSet[str] = field(default_factory=frozenset)
    failed_tools: FrozenSet[str] = field(default_factory=frozenset)
    recent_step_confidences: Tuple[float, ...] = ()

    @property
    def budget_ratio(self) -> float:
        if self.initial_budget <= 0:
            return 0.0
        return max(0.0, min(1.0, self.remaining_budget / self.initial_budget))

    @property
    def rolling_etd(self) -> float:
        """Error Token Density (error_tokens / total context tokens)."""
        denom = max(self.history_tokens, 1)
        return min(1.0, max(0.0, self.error_tokens / denom))


@dataclass
class StepRecord:
    """Observed outcome of a single agent scheduling step."""

    step_idx: int
    action: Action
    predicted_gain: float
    predicted_confidence: float
    calibrated_confidence: float
    predicted_cost: float
    realized_model_cost: float
    realized_tool_cost: float
    realized_switch_cost: float
    realized_schema_cost: float
    tool_succeeded: bool
    made_progress: bool
    semantic_logprob_conf: Optional[float] = None
    output_tokens: int = 0
    error_tokens_added: int = 0

    @property
    def realized_total_cost(self) -> float:
        return (
            self.realized_model_cost
            + self.realized_tool_cost
            + self.realized_switch_cost
            + self.realized_schema_cost
        )


@dataclass
class EpisodeRecord:
    """Full trajectory record for episode-level evaluation and risk control."""

    query_id: str
    task_type: str
    policy_name: str
    steps: List[StepRecord]
    task_success: bool
    optimal_tool_cost: float = 0.0
    blocking_events: int = 0
    metadata: Dict[str, float] = field(default_factory=dict)

    @property
    def total_cost(self) -> float:
        return float(sum(s.realized_total_cost for s in self.steps))

    @property
    def total_model_cost(self) -> float:
        return float(
            sum(s.realized_model_cost + s.realized_switch_cost + s.realized_schema_cost for s in self.steps)
        )

    @property
    def total_tool_cost(self) -> float:
        return float(sum(s.realized_tool_cost for s in self.steps))

    @property
    def num_steps(self) -> int:
        return len(self.steps)
