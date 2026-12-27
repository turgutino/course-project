"""CostBench bridge for zero-API-cost simulation and pluggable real-LLM evaluation.

Wraps external/costbench (tools_ready_in_memory, GroundtruthSolver, dynamic cost/ban shifts)
into routerkit.agent's unified EpisodeRecord contract without modifying external/costbench.
"""

from dataclasses import dataclass
import json
import os
import sys
from typing import Any, Dict, FrozenSet, List, Optional, Protocol, Tuple

import numpy as np

from .cost_model import UnifiedCostEstimator
from .decision_model import BaseDecisionModel, goal_reached
from .types import Action, AgentState, EpisodeRecord, ModelSpec, StepRecord, ToolSpec
from .uncertainty import BetaBinomialToolTracker, semantic_token_logprob_uq


def _ensure_costbench_on_path(costbench_root: Optional[str] = None) -> str:
    if costbench_root is None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        costbench_root = os.path.join(repo_root, "external", "costbench")
    if costbench_root not in sys.path:
        sys.path.insert(0, costbench_root)
    return costbench_root


def load_costbench_queries(
    split: str = "test",
    limit: Optional[int] = None,
    costbench_root: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Load official CostBench train (6,000) or test (1,000) filtered queries."""
    root = _ensure_costbench_on_path(costbench_root)
    if split == "test":
        path = os.path.join(root, "env", "data", "runtime", "queries", "filtered_queries.json")
    elif split == "train":
        path = os.path.join(root, "env", "data", "runtime", "train_queries", "train", "filtered_queries.json")
    else:
        raise ValueError("split must be 'train' or 'test'")
    with open(path, "r", encoding="utf-8") as f:
        queries = json.load(f)
    return queries[:limit] if limit is not None else queries


@dataclass
class CostBenchTaskInstance:
    """In-memory CostBench task instance with exact Dijkstra optimal cost."""

    query_id: str
    task_type: str
    initial_types: FrozenSet[str]
    target_types: FrozenSet[str]
    tools: Dict[str, ToolSpec]
    optimal_tool_cost: float
    optimal_path: List[str]


def build_costbench_instance(
    query: Dict[str, Any],
    refinement_level: int = 2,
    tool_creation_seed: int = 42,
    min_atomic_cost: int = 15,
    max_atomic_cost: int = 25,
    noise_std: float = 0.1,
    ban_longest_tool: bool = True,
    costbench_root: Optional[str] = None,
) -> CostBenchTaskInstance:
    """Build a reproducible in-memory CostBench task using the official registry & solver."""
    _ensure_costbench_on_path(costbench_root)
    from env.core.base_types import create_tool_from_dict
    from env.domains.travel.tool_registry import tools_ready_in_memory
    from env.utils.solver import GroundtruthSolver

    task_type = str(query["task"])
    query_id = str(query["query_id"])
    raw = tools_ready_in_memory(
        refinement_level=refinement_level,
        min_atomic_cost=min_atomic_cost,
        max_atomic_cost=max_atomic_cost,
        noise_std=noise_std,
        random_seed=tool_creation_seed,
        ban_longest_tool=ban_longest_tool,
    )
    raw_tools = raw.get("tools", {})
    cb_tools = {
        name: create_tool_from_dict({**td, "name": name})
        for name, td in raw_tools.items()
    }
    solver = GroundtruthSolver(cb_tools)
    init_types = solver._infer_initial_state(task_type)
    target_types = frozenset(solver._infer_target_types(task_type))
    opt = solver.solve(task_type)

    tool_specs: Dict[str, ToolSpec] = {}
    opt_set = set(opt.tools)
    task_kw = task_type.lower()
    for name, td in raw_tools.items():
        # Keep only tools belonging to this task domain (14 tools vs 84 across all 6 domains)
        if task_kw not in name.lower() and name not in opt_set:
            continue
        comps = td.get("components") or td.get("atomic_tools") or []
        span = int(td.get("step_length", td.get("length", len(comps) if len(comps) > 1 else 1)))
        if span <= 1 and ("_to_" in name or "Composite" in name):
            span = max(2, len(td.get("input_types", [])))
        is_comp = bool(td.get("is_composite", span > 1 or "_to_" in name or "Composite" in name))
        tool_specs[name] = ToolSpec(
            name=name,
            input_types=tuple(td["input_types"]),
            output_type=str(td["output_type"]),
            dynamic_cost=float(td["cost"]),
            schema_tokens=220 if is_comp else 150,
            is_idempotent=True,
            is_composite=is_comp,
            is_banned=False,
            step_span=max(1, span),
        )

    return CostBenchTaskInstance(
        query_id=query_id,
        task_type=task_type,
        initial_types=init_types,
        target_types=target_types,
        tools=tool_specs,
        optimal_tool_cost=float(opt.total_cost),
        optimal_path=list(opt.tools),
    )


class ModelBackend(Protocol):
    """Pluggable model execution backend (MockModelBackend now; DeepSeek / v4.1-flash next)."""

    def execute_tool_call(
        self,
        model: ModelSpec,
        tool: ToolSpec,
        state: AgentState,
    ) -> Tuple[bool, int, float, int]:
        """Return (call_valid, output_tokens, semantic_logprob_conf, error_tokens_added)."""
        ...


class MockModelBackend:
    """Deterministic zero-API-cost simulator reflecting tier competence and logprob signals."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def execute_tool_call(
        self,
        model: ModelSpec,
        tool: ToolSpec,
        state: AgentState,
    ) -> Tuple[bool, int, float, int]:
        # Higher tiers handle composite tools and error-polluted context more reliably
        p_ok = model.prior_competence
        if tool.is_composite and model.tier == 0:
            p_ok -= 0.18
        if state.rolling_etd > 0.30 and model.tier == 0:
            p_ok -= 0.20
        p_ok = float(np.clip(p_ok, 0.10, 0.98))

        ok = bool(self.rng.random() < p_ok)
        out_tokens = int(max(32, self.rng.normal(model.expected_output_tokens, 30)))

        # Simulate semantic-token logprobs (higher when valid, lower when error)
        mean_lp = float(self.rng.normal(-0.18 if ok else -0.85, 0.10))
        logprobs = [-0.01, -0.02, mean_lp, mean_lp - 0.05, -0.01]
        mask = [False, False, True, True, False]  # exclude JSON syntax boilerplate
        uq = semantic_token_logprob_uq(logprobs, mask)
        err_tokens = 0 if ok else 180
        return ok, out_tokens, uq["confidence"], err_tokens


class CostBenchEpisodeRunner:
    """Runs multi-step CostBench episodes with optional dynamic ban_tool / cost_change shifts."""

    def __init__(
        self,
        models: Dict[str, ModelSpec],
        backend: ModelBackend,
        cost_estimator: Optional[UnifiedCostEstimator] = None,
        max_steps: int = 15,
        initial_budget: float = 1.0,
    ):
        self.models = models
        self.backend = backend
        self.cost_estimator = cost_estimator or UnifiedCostEstimator()
        self.max_steps = int(max_steps)
        self.initial_budget = float(initial_budget)

    def run_episode(
        self,
        instance: CostBenchTaskInstance,
        policy: BaseDecisionModel,
        dynamic_mode: Optional[str] = None,
        trigger_step: int = 1,
        seed: int = 0,
    ) -> EpisodeRecord:
        rng = np.random.default_rng(seed)
        tools = dict(instance.tools)
        tracker = BetaBinomialToolTracker()

        state = AgentState(
            query_id=instance.query_id,
            task_type=instance.task_type,
            step_idx=0,
            max_steps=self.max_steps,
            remaining_budget=self.initial_budget,
            initial_budget=self.initial_budget,
            current_model=None,
            history_tokens=256,
            error_tokens=0,
            available_types=instance.initial_types,
            target_types=instance.target_types,
            failed_tools=frozenset(),
        )

        steps: List[StepRecord] = []
        blocking_events = 0
        banned_tool_name: Optional[str] = None

        for step_idx in range(self.max_steps):
            state.step_idx = step_idx

            # Inject dynamic CostBench shift mid-episode
            if dynamic_mode and step_idx == trigger_step and blocking_events == 0:
                if dynamic_mode == "cost_change":
                    # Double cost of half the tools (tests zero-retraining adaptation)
                    names = sorted(tools.keys())
                    for nm in names[::2]:
                        t = tools[nm]
                        tools[nm] = ToolSpec(
                            name=t.name,
                            input_types=t.input_types,
                            output_type=t.output_type,
                            dynamic_cost=t.dynamic_cost * 2.5,
                            schema_tokens=t.schema_tokens,
                            is_idempotent=t.is_idempotent,
                            is_composite=t.is_composite,
                            is_banned=t.is_banned,
                            step_span=t.step_span,
                        )
                    blocking_events += 1
                elif dynamic_mode == "ban_tool":
                    # Ban a currently optimal/admissible tool (remains visible, fails on call)
                    if instance.optimal_path:
                        banned_tool_name = instance.optimal_path[min(step_idx, len(instance.optimal_path) - 1)]
                    else:
                        banned_tool_name = str(rng.choice(sorted(tools.keys())))
                    blocking_events += 1

            decision = policy.select_action(state, self.models, tools, tracker)
            if decision.action.kind == "stop":
                break

            assert decision.action.model_name is not None and decision.action.tool_name is not None
            model = self.models[decision.action.model_name]
            tool = tools[decision.action.tool_name]

            if banned_tool_name is not None and tool.name == banned_tool_name:
                # Dynamic ban observed at runtime: tool call fails with error tokens
                call_ok = False
                out_tokens = 64
                sem_conf = 0.25
                err_added = 160
                tracker.update(tool.name, succeeded=False, banned_observed=True)
                state.failed_tools = frozenset(state.failed_tools | {tool.name})
            else:
                call_ok, out_tokens, sem_conf, err_added = self.backend.execute_tool_call(model, tool, state)
                tracker.update(tool.name, succeeded=call_ok, banned_observed=False)
                if call_ok:
                    state.available_types = frozenset(state.available_types | {tool.output_type})

            cb = decision.cost_breakdown
            # Use exact realized API token usage when provided by backend (e.g. OpenAICompatibleBackend)
            usage = getattr(self.backend, "last_usage", None)
            if isinstance(usage, dict) and usage.get("completion_tokens", 0) > 0:
                in_hit = int(usage.get("prompt_cache_hit_tokens", 0))
                in_miss = int(usage.get("prompt_cache_miss_tokens", 0))
                in_tot = int(usage.get("prompt_tokens", 0))
                if in_hit + in_miss == 0 and in_tot > 0:
                    in_miss = in_tot
                realized_m_cost = (
                    in_miss * model.input_price_per_1m
                    + in_hit * model.effective_cached_price()
                    + out_tokens * model.output_price_per_1m
                ) / 1e6
                realized_switch = 0.0  # already reflected in actual prompt_cache_miss_tokens
                realized_schema = 0.0  # already included in actual prompt_tokens
            else:
                realized_m_cost = cb.model_token_cost
                realized_switch = cb.switch_penalty_cost
                realized_schema = cb.schema_token_cost

            rec = StepRecord(
                step_idx=step_idx,
                action=decision.action,
                predicted_gain=decision.predicted_gain,
                predicted_confidence=decision.predicted_confidence,
                calibrated_confidence=decision.calibrated_confidence,
                predicted_cost=cb.expected_cost,
                realized_model_cost=realized_m_cost,
                realized_tool_cost=cb.tool_execution_cost if call_ok else 0.0,
                realized_switch_cost=realized_switch,
                realized_schema_cost=realized_schema,
                tool_succeeded=call_ok,
                made_progress=call_ok,
                semantic_logprob_conf=sem_conf,
                output_tokens=out_tokens,
                error_tokens_added=err_added,
            )
            steps.append(rec)

            state.current_model = model.name
            state.history_tokens += out_tokens + err_added + 120
            state.error_tokens += err_added
            state.remaining_budget = max(0.0, state.remaining_budget - rec.realized_total_cost)

            if goal_reached(state):
                break

        return EpisodeRecord(
            query_id=instance.query_id,
            task_type=instance.task_type,
            policy_name=policy.name,
            steps=steps,
            task_success=goal_reached(state),
            optimal_tool_cost=instance.optimal_tool_cost,
            blocking_events=blocking_events,
        )
