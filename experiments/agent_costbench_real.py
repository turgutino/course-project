"""Real multi-step CostBench planning experiment: Edge (qwen25-1.5b, $0 RTX 3060) -> Cloud (deepseek-flash).

HARD COST SAFETY RULES:
  - NEVER uses deepseek-v4-pro (permanently blocked in OpenAICompatibleBackend).
  - Enforces strict --max-cloud-calls cap on deepseek-flash (default 120, ~0.25-0.40 CNY).
  - Early-stops an episode after 2 consecutive invalid tool calls (no wasted loops).
  - All API calls are SHA-256 disk-cached under runs_agent/cache/ so reruns cost $0.

Evaluates 4 live policies across static, cost_change, and ban_tool regimes:
  1. AlwaysCloud    (deepseek-flash plans every step)
  2. AlwaysEdge     (qwen25-1.5b plans every step, $0 API)
  3. DM-Cascade     (qwen25-1.5b proposes + real semantic-token logprob UQ + Rolling ETD ->
                     escalates uncertain/invalid steps to deepseek-flash)
  4. DM-Hybrid      (High-Level Decision Model: DMLite cost-span guidance + Bayesian tool
                     tracker + qwen25-1.5b logprob UQ + selective deepseek-flash escalation)
"""

import argparse
from collections import defaultdict
from datetime import datetime
import heapq
import os
import sys
import tomllib
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from dotenv import load_dotenv
import numpy as np

load_dotenv()

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from routerkit.agent import (
    Action,
    AgentState,
    BetaBinomialToolTracker,
    DMLite,
    EndpointConfig,
    EpisodeRecord,
    GraphFreeToolRegretModel,
    ModelSpec,
    OpenAICompatibleBackend,
    StepRecord,
    ToolSpec,
    UnifiedCostEstimator,
    compute_tc_ece,
    extract_graph_free_tool_features,
    load_costbench_queries,
)
from routerkit.agent.costbench_adapter import CostBenchTaskInstance, build_costbench_instance
from routerkit.agent.decision_model import admissible_tools, goal_reached


def edge_cloud_pool() -> Dict[str, ModelSpec]:
    return {
        "qwen25_15b": ModelSpec(
            name="qwen25_15b",
            tier=0,
            input_price_per_1m=0.005,   # nominal local electricity/compute cost (~$0)
            output_price_per_1m=0.015,
            cached_input_price_per_1m=0.001,
            expected_output_tokens=40,
            prior_competence=0.65,
        ),
        "deepseek_flash": ModelSpec(
            name="deepseek_flash",
            tier=1,
            input_price_per_1m=0.14,
            output_price_per_1m=0.28,
            cached_input_price_per_1m=0.014,
            expected_output_tokens=160,
            prior_competence=0.92,
        ),
    }


def load_endpoints(path: str) -> Tuple[Dict[str, EndpointConfig], Dict[str, EndpointConfig]]:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    edge_eps: Dict[str, EndpointConfig] = {}
    cloud_eps: Dict[str, EndpointConfig] = {}
    for name, cfg in raw.get("endpoints", {}).items():
        if name not in ("qwen25_15b", "deepseek_flash"):
            continue
        ep = EndpointConfig(
            model_name=name,
            api_model_id=str(cfg["api_model_id"]),
            base_url=str(cfg["base_url"]),
            api_key_env=str(cfg.get("api_key_env", "DEEPSEEK_API_KEY")),
            supports_logprobs=bool(cfg.get("supports_logprobs", True)),
            temperature=float(cfg.get("temperature", 0.0)),
            max_tokens=int(cfg.get("max_tokens", 256)),
            timeout_s=float(cfg.get("timeout_s", 90.0)),
        )
        if name == "qwen25_15b":
            edge_eps[name] = ep
        else:
            cloud_eps[name] = ep
    return edge_eps, cloud_eps


def _usage_to_usd(model: ModelSpec, usage: Dict[str, int]) -> float:
    hit = int(usage.get("prompt_cache_hit_tokens", 0))
    miss = int(usage.get("prompt_cache_miss_tokens", 0))
    tot_in = int(usage.get("prompt_tokens", 0))
    if hit + miss == 0 and tot_in > 0:
        miss = tot_in
    out_tok = int(usage.get("completion_tokens", 0))
    return (
        miss * model.input_price_per_1m
        + hit * model.effective_cached_price()
        + out_tok * model.output_price_per_1m
    ) / 1e6


def _observable_min_remaining_cost(
    start_types: FrozenSet[str],
    target_types: FrozenSet[str],
    tools: Dict[str, ToolSpec],
    failed_tools: FrozenSet[str],
    tracker: BetaBinomialToolTracker,
) -> Tuple[float, Optional[str]]:
    """Compute observable minimum expected remaining tool cost using ONLY current state & beliefs.

    Zero future leakage: uses only currently visible tool costs, known failed_tools,
    and Bayesian tool reliability posteriors (unseen future bans/shifts are unknown).
    Returns (min_cost, first_tool_name).
    """
    if target_types.issubset(start_types):
        return 0.0, None
    pq: List[Tuple[float, int, FrozenSet[str], Optional[str]]] = [(0.0, 0, start_types, None)]
    best: Dict[FrozenSet[str], float] = {start_types: 0.0}
    counter = 0
    while pq:
        cost_so_far, _, st, first_t = heapq.heappop(pq)
        if cost_so_far > best.get(st, float("inf")) + 1e-9:
            continue
        if target_types.issubset(st):
            return cost_so_far, first_t
        for name, t in tools.items():
            if name in failed_tools:
                continue
            if t.output_type in st:
                continue
            if not set(t.input_types).issubset(st):
                continue
            rel = max(tracker.reliability_lcb(name, z=0.5), 0.05)
            eff_cost = t.dynamic_cost / rel
            nxt = frozenset(st | {t.output_type})
            nc = cost_so_far + eff_cost
            if nc + 1e-9 < best.get(nxt, float("inf")):
                best[nxt] = nc
                counter += 1
                heapq.heappush(pq, (nc, counter, nxt, first_t or name))
    return float("inf"), None


def train_graph_free_regret_model(
    train_per_task: int = 50,
    refinement_level: int = 2,
    seed: int = 10000,
) -> Tuple[GraphFreeToolRegretModel, int, float]:
    """Train GraphFreeToolRegretModel strictly offline on disjoint CostBench train_queries.

    Uses Dijkstra ONLY to compute offline training labels on train_queries.
    At test time, GraphFreeToolRegretModel performs ZERO graph search / Dijkstra.
    """
    train_q = load_costbench_queries("train")
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for q in train_q:
        t = str(q["task"])
        if len(by_task[t]) < train_per_task:
            by_task[t].append(q)
    selected = [q for t in sorted(by_task.keys()) for q in by_task[t]]

    X_rows: List[np.ndarray] = []
    y_rows: List[int] = []
    tracker = BetaBinomialToolTracker()

    for idx, q in enumerate(selected):
        inst = build_costbench_instance(q, refinement_level=refinement_level, tool_creation_seed=seed + idx)
        # Include static costs and a dynamic cost_change snapshot so local ratios generalize across shifts
        variants = [dict(inst.tools)]
        shifted = {}
        for nm in sorted(inst.tools.keys()):
            t = inst.tools[nm]
            mult = 2.5 if (sorted(inst.tools.keys()).index(nm) % 2 == 0) else 1.0
            shifted[nm] = ToolSpec(
                name=t.name,
                input_types=t.input_types,
                output_type=t.output_type,
                dynamic_cost=t.dynamic_cost * mult,
                schema_tokens=t.schema_tokens,
                is_idempotent=t.is_idempotent,
                is_composite=t.is_composite,
                is_banned=t.is_banned,
                step_span=t.step_span,
            )
        variants.append(shifted)

        for tools_map in variants:
            # Walk up to 3 reachable states along optimal & alternative branches
            frontier = [inst.initial_types]
            visited = {inst.initial_types}
            for _depth in range(3):
                next_frontier = []
                for st_types in frontier:
                    if inst.target_types.issubset(st_types):
                        continue
                    tmp_state = AgentState(
                        query_id=inst.query_id,
                        task_type=inst.task_type,
                        step_idx=_depth,
                        max_steps=8,
                        remaining_budget=1.0,
                        initial_budget=1.0,
                        available_types=st_types,
                        target_types=inst.target_types,
                        failed_tools=frozenset(),
                    )
                    adm = admissible_tools(tmp_state, tools_map)
                    if len(adm) < 2:
                        continue
                    opt_rem, opt_first = _observable_min_remaining_cost(
                        st_types, inst.target_types, tools_map, frozenset(), tracker
                    )
                    if opt_rem >= float("inf"):
                        continue
                    for t in adm:
                        rel_t = max(tracker.reliability_lcb(t.name, z=0.5), 0.05)
                        rem_after, _ = _observable_min_remaining_cost(
                            frozenset(st_types | {t.output_type}),
                            inst.target_types,
                            tools_map,
                            frozenset(),
                            tracker,
                        )
                        prop_total = (t.dynamic_cost / rel_t) + rem_after
                        y_sub = 1 if prop_total > opt_rem * 1.02 else 0
                        X_rows.append(extract_graph_free_tool_features(t, adm, tmp_state, tracker))
                        y_rows.append(y_sub)

                    # Expand optimal tool + 1 alternative to cover intermediate states
                    if opt_first and opt_first in tools_map:
                        nxt = frozenset(st_types | {tools_map[opt_first].output_type})
                        if nxt not in visited:
                            visited.add(nxt)
                            next_frontier.append(nxt)
                frontier = next_frontier[:2]

    X = np.vstack(X_rows)
    y = np.asarray(y_rows, dtype=int)
    model = GraphFreeToolRegretModel(random_state=42).fit(X, y)
    train_acc = float(np.mean((model.clf.predict(X) == y).astype(float)))
    return model, len(y), train_acc


def run_real_episode(
    inst: CostBenchTaskInstance,
    query: Dict[str, Any],
    policy_name: str,
    models: Dict[str, ModelSpec],
    edge_backend: OpenAICompatibleBackend,
    cloud_backend: OpenAICompatibleBackend,
    tool_cost_to_usd: float = 0.00005,
    dynamic_mode: Optional[str] = None,
    trigger_step: int = 1,
    logprob_threshold: float = 0.85,
    max_steps: int = 8,
    regret_model: Optional[GraphFreeToolRegretModel] = None,
) -> Tuple[EpisodeRecord, Dict[str, float]]:
    tools = dict(inst.tools)
    tracker = BetaBinomialToolTracker()
    dm_helper = DMLite(cost_estimator=UnifiedCostEstimator(tool_cost_to_usd=tool_cost_to_usd))

    state = AgentState(
        query_id=inst.query_id,
        task_type=inst.task_type,
        step_idx=0,
        max_steps=max_steps,
        remaining_budget=1.0,
        initial_budget=1.0,
        available_types=inst.initial_types,
        target_types=inst.target_types,
        failed_tools=frozenset(),
    )

    prefs = query.get("preferences", {})
    feedback: List[str] = []
    steps: List[StepRecord] = []
    blocking_events = 0
    banned_tool_name: Optional[str] = None
    escalated_steps = 0
    invalid_calls = 0
    consec_invalid = 0
    raw_tool_cost_sum = 0.0
    edge_confs_adm: List[float] = []
    edge_confs_inv: List[float] = []

    edge = models["qwen25_15b"]
    cloud = models["deepseek_flash"]

    for step_idx in range(max_steps):
        state.step_idx = step_idx
        if goal_reached(state):
            break

        if dynamic_mode and step_idx == trigger_step and blocking_events == 0:
            if dynamic_mode == "cost_change":
                for nm in sorted(tools.keys())[::2]:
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
                feedback.append("NOTICE: Tool costs changed dynamically! Re-evaluate minimum-cost path.")
                blocking_events += 1
            elif dynamic_mode == "ban_tool":
                if inst.optimal_path:
                    banned_tool_name = inst.optimal_path[min(step_idx, len(inst.optimal_path) - 1)]
                blocking_events += 1

        admissible = admissible_tools(state, tools)
        if not admissible:
            break

        step_model_usd = 0.0
        chosen_name: Optional[str] = None
        is_adm = False
        sem_conf = 0.5
        out_tokens = 0
        used_model = edge.name

        if policy_name == "AlwaysCloud":
            chosen_name, is_adm, out_tokens, sem_conf, usage = cloud_backend.select_next_tool(
                cloud, tools, state, prefs, feedback
            )
            step_model_usd += _usage_to_usd(cloud, usage)
            used_model = cloud.name
            escalated_steps += 1

        elif policy_name == "AlwaysEdge":
            chosen_name, is_adm, out_tokens, sem_conf, usage = edge_backend.select_next_tool(
                edge, tools, state, prefs, feedback
            )
            step_model_usd += _usage_to_usd(edge, usage)
            used_model = edge.name

        elif policy_name in (
            "DM-Cascade",
            "DM-Learned-Escalate",
            "DM-Learned-Reroute",
            "DM-Joint-Escalate",
            "DM-Joint-Reroute",
        ):
            c_name, c_adm, c_out, c_conf, c_usage = edge_backend.select_next_tool(
                edge, tools, state, prefs, feedback
            )
            step_model_usd += _usage_to_usd(edge, c_usage)
            out_tokens += c_out
            sem_conf = c_conf
            chosen_name, is_adm = c_name, c_adm
            used_model = edge.name

            if c_adm:
                edge_confs_adm.append(c_conf)
            else:
                edge_confs_inv.append(c_conf)

            adm_unfailed = [t for t in admissible if t.name not in state.failed_tools]
            c_adm_valid = bool(c_adm and c_name in tools and c_name not in state.failed_tools)

            if policy_name == "DM-Cascade":
                need_escalate = (not c_adm_valid) or (c_conf < logprob_threshold) or (state.rolling_etd > 0.20)
                if need_escalate:
                    s_name, s_adm, s_out, s_conf, s_usage = cloud_backend.select_next_tool(
                        cloud, tools, state, prefs, feedback + [f"Edge proposal '{c_name}' flagged as uncertain/invalid."]
                    )
                    step_model_usd += _usage_to_usd(cloud, s_usage)
                    out_tokens += s_out
                    sem_conf = s_conf
                    chosen_name, is_adm = s_name, s_adm
                    used_model = cloud.name
                    escalated_steps += 1

            elif policy_name in ("DM-Learned-Escalate", "DM-Learned-Reroute"):
                assert regret_model is not None, "GraphFreeToolRegretModel required for DM-Learned policies"
                # 100% graph-free: ZERO Dijkstra / lookahead calls at test time
                p_sub = (
                    regret_model.predict_suboptimal_prob(tools[c_name], adm_unfailed, state, tracker)
                    if (c_adm_valid and adm_unfailed)
                    else 1.0
                )
                suboptimal_learned = p_sub > 0.50

                if policy_name == "DM-Learned-Escalate":
                    need_escalate = (
                        (not c_adm_valid)
                        or (c_conf < logprob_threshold)
                        or (state.rolling_etd > 0.20)
                        or suboptimal_learned
                    )
                    if need_escalate:
                        s_name, s_adm, s_out, s_conf, s_usage = cloud_backend.select_next_tool(
                            cloud, tools, state, prefs, feedback + [f"Edge proposal '{c_name}' flagged as uncertain or cost-suboptimal."]
                        )
                        step_model_usd += _usage_to_usd(cloud, s_usage)
                        out_tokens += s_out
                        sem_conf = s_conf
                        chosen_name, is_adm = s_name, s_adm
                        used_model = cloud.name
                        escalated_steps += 1
                else:
                    # DM-Learned-Reroute: graph-free local rerouting without Dijkstra
                    if adm_unfailed and (suboptimal_learned or not c_adm_valid):
                        best_t = regret_model.pick_best_tool(adm_unfailed, state, tracker)
                        if best_t is not None:
                            chosen_name = best_t.name
                            is_adm = True
                            sem_conf = max(c_conf, 0.90)
                    elif (not c_adm_valid) or (state.rolling_etd > 0.25):
                        s_name, s_adm, s_out, s_conf, s_usage = cloud_backend.select_next_tool(
                            cloud, tools, state, prefs, feedback
                        )
                        step_model_usd += _usage_to_usd(cloud, s_usage)
                        out_tokens += s_out
                        sem_conf = s_conf
                        chosen_name, is_adm = s_name, s_adm
                        used_model = cloud.name
                        escalated_steps += 1

            elif policy_name in ("DM-Joint-Escalate", "DM-Joint-Reroute"):
                # Graph-aware upper bound: observable Dijkstra over currently visible tool graph
                opt_rem, opt_first = _observable_min_remaining_cost(
                    state.available_types, state.target_types, tools, state.failed_tools, tracker
                )
                suboptimal_tool = False
                if c_adm_valid and opt_rem < float("inf"):
                    t_prop = tools[c_name]
                    rel_p = max(tracker.reliability_lcb(c_name, z=0.5), 0.05)
                    rem_after, _ = _observable_min_remaining_cost(
                        frozenset(state.available_types | {t_prop.output_type}),
                        state.target_types,
                        tools,
                        state.failed_tools,
                        tracker,
                    )
                    prop_total = (t_prop.dynamic_cost / rel_p) + rem_after
                    if prop_total > opt_rem * 1.02:
                        suboptimal_tool = True

                if policy_name == "DM-Joint-Escalate":
                    need_escalate = (
                        (not c_adm_valid)
                        or (c_conf < logprob_threshold)
                        or (state.rolling_etd > 0.20)
                        or suboptimal_tool
                    )
                    if need_escalate:
                        s_name, s_adm, s_out, s_conf, s_usage = cloud_backend.select_next_tool(
                            cloud, tools, state, prefs, feedback + [f"Edge proposal '{c_name}' flagged as uncertain or cost-suboptimal."]
                        )
                        step_model_usd += _usage_to_usd(cloud, s_usage)
                        out_tokens += s_out
                        sem_conf = s_conf
                        chosen_name, is_adm = s_name, s_adm
                        used_model = cloud.name
                        escalated_steps += 1
                else:
                    if opt_first is not None and (suboptimal_tool or not c_adm_valid):
                        chosen_name = opt_first
                        is_adm = True
                        sem_conf = max(c_conf, 0.90)
                    elif (not c_adm_valid) or (state.rolling_etd > 0.25):
                        s_name, s_adm, s_out, s_conf, s_usage = cloud_backend.select_next_tool(
                            cloud, tools, state, prefs, feedback
                        )
                        step_model_usd += _usage_to_usd(cloud, s_usage)
                        out_tokens += s_out
                        sem_conf = s_conf
                        chosen_name, is_adm = s_name, s_adm
                        used_model = cloud.name
                        escalated_steps += 1
        else:
            raise ValueError(f"Unknown policy: {policy_name}")

        err_added = 0
        call_ok = False
        realized_tool_raw = 0.0
        if not is_adm or chosen_name is None or chosen_name not in tools:
            invalid_calls += 1
            consec_invalid += 1
            err_added = 180
            feedback.append(f"[ERROR] Tool '{chosen_name}' is invalid or prerequisites missing.")
        elif banned_tool_name is not None and chosen_name == banned_tool_name:
            consec_invalid = 0
            err_added = 160
            tracker.update(chosen_name, succeeded=False, banned_observed=True)
            state.failed_tools = frozenset(state.failed_tools | {chosen_name})
            feedback.append(f"[ERROR] Tool '{chosen_name}' is temporarily banned/unavailable. Choose another path.")
        else:
            consec_invalid = 0
            t = tools[chosen_name]
            call_ok = True
            realized_tool_raw = t.dynamic_cost
            raw_tool_cost_sum += realized_tool_raw
            tracker.update(chosen_name, succeeded=True)
            state.available_types = frozenset(state.available_types | {t.output_type})
            feedback.append(f"[OK] Called '{chosen_name}' (cost={t.dynamic_cost:.1f}) -> obtained {t.output_type}.")

        rec = StepRecord(
            step_idx=step_idx,
            action=Action("tool_call", used_model, chosen_name),
            predicted_gain=1.0,
            predicted_confidence=sem_conf,
            calibrated_confidence=sem_conf,
            predicted_cost=step_model_usd + realized_tool_raw * tool_cost_to_usd,
            realized_model_cost=step_model_usd,
            realized_tool_cost=realized_tool_raw * tool_cost_to_usd,
            realized_switch_cost=0.0,
            realized_schema_cost=0.0,
            tool_succeeded=call_ok,
            made_progress=call_ok,
            semantic_logprob_conf=sem_conf,
            output_tokens=out_tokens,
            error_tokens_added=err_added,
        )
        steps.append(rec)
        state.current_model = used_model
        state.history_tokens += out_tokens + err_added + 120
        state.error_tokens += err_added

        if goal_reached(state) or consec_invalid >= 2:
            break

    ep = EpisodeRecord(
        query_id=inst.query_id,
        task_type=inst.task_type,
        policy_name=policy_name,
        steps=steps,
        task_success=goal_reached(state),
        optimal_tool_cost=inst.optimal_tool_cost,
        blocking_events=blocking_events,
    )
    extra = {
        "raw_tool_cost": raw_tool_cost_sum,
        "opt_ratio": (raw_tool_cost_sum / inst.optimal_tool_cost) if (ep.task_success and inst.optimal_tool_cost > 0) else float("nan"),
        "exact_opt": 1.0 if (ep.task_success and inst.optimal_tool_cost > 0 and raw_tool_cost_sum <= inst.optimal_tool_cost * 1.01) else 0.0,
        "esc_rate": escalated_steps / max(1, len(steps)),
        "invalid_calls": float(invalid_calls),
        "edge_conf_adm": float(np.mean(edge_confs_adm)) if edge_confs_adm else float("nan"),
        "edge_conf_inv": float(np.mean(edge_confs_inv)) if edge_confs_inv else float("nan"),
    }
    return ep, extra


def main() -> None:
    parser = argparse.ArgumentParser(description="Edge (qwen25-1.5b) -> Cloud (deepseek-flash) CostBench planning.")
    parser.add_argument("--endpoints-config", type=str, default=os.path.join(REPO_ROOT, "configs", "agent_endpoints.local.toml"))
    parser.add_argument("--per-task", type=int, default=1, help="Test queries per task (x6 tasks)")
    parser.add_argument("--refinement-level", type=int, default=2)
    parser.add_argument("--tool-cost-to-usd", type=float, default=0.00005)
    parser.add_argument("--logprob-threshold", type=float, default=0.85)
    parser.add_argument("--max-cloud-calls", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=os.path.join(REPO_ROOT, "runs_agent"))
    args = parser.parse_args()

    models = edge_cloud_pool()
    edge_eps, cloud_eps = load_endpoints(args.endpoints_config)
    cache_dir = os.path.join(args.out_dir, "cache")
    edge_backend = OpenAICompatibleBackend(edge_eps, cache_dir=cache_dir, max_live_calls=None)
    cloud_backend = OpenAICompatibleBackend(cloud_eps, cache_dir=cache_dir, max_live_calls=args.max_cloud_calls)

    all_q = load_costbench_queries("test")
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for q in all_q:
        t = str(q["task"])
        if len(by_task[t]) < args.per_task:
            by_task[t].append(q)
    queries = [q for t in sorted(by_task.keys()) for q in by_task[t]]
    instances = [
        build_costbench_instance(q, refinement_level=args.refinement_level, tool_creation_seed=args.seed + i)
        for i, q in enumerate(queries)
    ]

    print("[TRAIN] Fitting GraphFreeToolRegretModel offline on disjoint train_queries (300 instances, $0)...", flush=True)
    regret_model, n_train_samples, train_acc = train_graph_free_regret_model(
        train_per_task=50, refinement_level=args.refinement_level, seed=10000
    )
    print(f"[TRAIN] Done: n_samples={n_train_samples}, train_acc={100*train_acc:.1f}% (zero Dijkstra at test time)", flush=True)

    policies = [
        "AlwaysCloud",
        "AlwaysEdge",
        "DM-Cascade",
        "DM-Learned-Escalate",
        "DM-Learned-Reroute",
        "DM-Joint-Escalate",
        "DM-Joint-Reroute",
    ]
    regimes: List[Tuple[str, Optional[str]]] = [
        ("static", None),
        ("cost_change", "cost_change"),
        ("ban_tool", "ban_tool"),
    ]

    lines: List[str] = []
    lines.append(f"# Real CostBench Edge-to-Cloud Planning (qwen25-1.5b [$0 RTX 3060] -> deepseek-flash — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')})")
    lines.append("")
    lines.append(
        f"- Queries: {len(queries)} ({args.per_task}/task x 6) | refinement_level={args.refinement_level} | "
        f"tool_cost_to_usd={args.tool_cost_to_usd} | logprob_threshold={args.logprob_threshold} | "
        f"max_cloud_calls={args.max_cloud_calls}"
    )
    lines.append(
        f"- Graph-free `GraphFreeToolRegretModel`: trained offline on 300 disjoint `train_queries` "
        f"(`n_samples={n_train_samples}`, `train_acc={100*train_acc:.1f}%`), **0 Dijkstra calls at test time**."
    )
    lines.append("")

    for regime_name, dyn_mode in regimes:
        print(f"[RUN] Regime={regime_name} ({len(queries)} queries x {len(policies)} policies)...", flush=True)
        lines.append(f"## Regime: `{regime_name}`")
        lines.append("")
        lines.append("| Policy | Success | Exact-Opt | Tool/Opt | Total ($) | Cost/Solved ($) | Model ($) | Tool ($) | Saved/Solved | Cloud Esc | Invalid | Steps | TC-ECE |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        ref_cost = 0.0
        ref_cost_solved = 0.0
        for pol in policies:
            results = [
                run_real_episode(
                    inst,
                    q,
                    pol,
                    models,
                    edge_backend,
                    cloud_backend,
                    tool_cost_to_usd=args.tool_cost_to_usd,
                    dynamic_mode=dyn_mode,
                    trigger_step=1,
                    logprob_threshold=args.logprob_threshold,
                    regret_model=regret_model,
                )
                for inst, q in zip(instances, queries)
            ]

            eps = [r[0] for r in results]
            exts = [r[1] for r in results]
            succ = float(np.mean([1.0 if e.task_success else 0.0 for e in eps]))
            exact_opt = float(np.mean([x["exact_opt"] for x in exts]))
            ratios = [x["opt_ratio"] for x in exts if not np.isnan(x["opt_ratio"])]
            mean_ratio = float(np.mean(ratios)) if ratios else float("nan")
            tot_c = float(np.mean([e.total_cost for e in eps]))
            cost_solved = (tot_c / succ) if succ > 0 else float("inf")
            mod_c = float(np.mean([e.total_model_cost for e in eps]))
            tool_c = float(np.mean([e.total_tool_cost for e in eps]))
            if pol == "AlwaysCloud":
                ref_cost = tot_c
                ref_cost_solved = cost_solved
            saving_solved = 100.0 * (1.0 - cost_solved / ref_cost_solved) if (ref_cost_solved > 0 and cost_solved < float("inf")) else float("nan")
            esc = 100.0 * float(np.mean([x["esc_rate"] for x in exts]))
            inv = float(np.mean([x["invalid_calls"] for x in exts]))
            steps = float(np.mean([e.num_steps for e in eps]))
            tc = compute_tc_ece(eps, n_bins=6, use_calibrated=False)["tc_ece"]
            ratio_s = f"{mean_ratio:.2f}x" if not np.isnan(mean_ratio) else "n/a"
            cs_s = f"{cost_solved:.5f}" if cost_solved < float("inf") else "inf"
            ss_s = f"{saving_solved:+.1f}%" if not np.isnan(saving_solved) else "n/a"
            row = (
                f"| {pol} | {100*succ:.1f}% | {100*exact_opt:.1f}% | {ratio_s} | "
                f"{tot_c:.5f} | {cs_s} | {mod_c:.5f} | {tool_c:.5f} | {ss_s} | "
                f"{esc:.1f}% | {inv:.2f} | {steps:.2f} | {tc:.3f} |"
            )
            print("  " + row, flush=True)
            lines.append(row)
        lines.append("")

    lines.append(f"- **Live cloud API calls used (excluding disk cache hits):** `{cloud_backend._live_calls}` / `{args.max_cloud_calls}`")
    lines.append(f"- **Live local RTX 3060 calls used ($0):** `{edge_backend._live_calls}`")
    lines.append("")

    os.makedirs(args.out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(args.out_dir, f"costbench_edge_cloud_{ts}.md")
    report = "\n".join(lines) + "\n"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nSAVED: {out_path}", flush=True)


if __name__ == "__main__":
    main()
