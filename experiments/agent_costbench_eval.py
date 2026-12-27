"""Honest multi-regime evaluation harness for routerkit.agent on CostBench.

Evaluates DMLite vs SkillOrchestraBaseline vs AlwaysFrontier vs AlwaysCheap vs
CostUnaware vs GreedyTool across three regimes:
  1. static (no dynamic disruption)
  2. cost_change (mid-episode 2.5x tool cost shift, zero retraining)
  3. ban_tool (mid-episode tool ban, zero retraining)

Outputs a timestamped create-only report under runs_agent/.
When run with --backend mock, results are explicitly labeled as pipeline/simulator
verification (NOT real LLM scientific measurements).
"""

import argparse
from collections import defaultdict
from datetime import datetime
import os
import sys
import tomllib
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
import numpy as np

load_dotenv()

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from routerkit.agent import (
    AlwaysCheapBaseline,
    AlwaysFrontierBaseline,
    BaseDecisionModel,
    CostBenchEpisodeRunner,
    CostUnawareBaseline,
    DMLite,
    EndpointConfig,
    EpisodeRecord,
    GreedyToolBaseline,
    MockModelBackend,
    ModelSpec,
    OpenAICompatibleBackend,
    SkillOrchestraBaseline,
    UnifiedCostEstimator,
    certify_episode_policy,
    compute_tc_ece,
    load_costbench_queries,
)
from routerkit.agent.costbench_adapter import CostBenchTaskInstance, build_costbench_instance


def deepseek_two_tier_pool() -> Dict[str, ModelSpec]:
    """Two-tier live DeepSeek API pool: deepseek-flash (Tier 0) + deepseek-v4-pro (Tier 1)."""
    return {
        "deepseek_flash": ModelSpec(
            name="deepseek_flash",
            tier=0,
            input_price_per_1m=0.14,
            output_price_per_1m=0.28,
            cached_input_price_per_1m=0.014,
            expected_output_tokens=160,
            prior_competence=0.80,
        ),
        "deepseek_v4_pro": ModelSpec(
            name="deepseek_v4_pro",
            tier=1,
            input_price_per_1m=0.55,
            output_price_per_1m=2.19,
            cached_input_price_per_1m=0.14,
            expected_output_tokens=480,
            prior_competence=0.95,
        ),
    }


def default_model_pool() -> Dict[str, ModelSpec]:
    """Three-tier model pool reflecting cheap local / mid API (DeepSeek/v4.1-flash) / frontier."""
    return {
        "cheap_8b": ModelSpec(
            name="cheap_8b",
            tier=0,
            input_price_per_1m=0.10,
            output_price_per_1m=0.30,
            expected_output_tokens=200,
            prior_competence=0.72,
        ),
        "deepseek_v41_flash": ModelSpec(
            name="deepseek_v41_flash",
            tier=1,
            input_price_per_1m=0.40,
            output_price_per_1m=1.20,
            expected_output_tokens=220,
            prior_competence=0.86,
        ),
        "frontier": ModelSpec(
            name="frontier",
            tier=2,
            input_price_per_1m=3.00,
            output_price_per_1m=12.00,
            expected_output_tokens=260,
            prior_competence=0.95,
        ),
    }


def sample_balanced_queries(split: str, per_task: int) -> List[Dict]:
    """Select an equal number of queries per CostBench task type (deterministic order)."""
    all_q = load_costbench_queries(split=split)
    by_task: Dict[str, List[Dict]] = defaultdict(list)
    for q in all_q:
        t = str(q["task"])
        if len(by_task[t]) < per_task:
            by_task[t].append(q)
    out: List[Dict] = []
    for t in sorted(by_task.keys()):
        out.extend(by_task[t])
    return out


def build_instances(queries: List[Dict], refinement_level: int, base_seed: int) -> List[CostBenchTaskInstance]:
    instances: List[CostBenchTaskInstance] = []
    for idx, q in enumerate(queries):
        instances.append(
            build_costbench_instance(
                q,
                refinement_level=refinement_level,
                tool_creation_seed=base_seed + idx,
            )
        )
    return instances


def summarize_episodes(episodes: List[EpisodeRecord], ref_cost: float) -> Dict[str, float]:
    succ = np.mean([1.0 if ep.task_success else 0.0 for ep in episodes]) if episodes else 0.0
    cost = float(np.mean([ep.total_cost for ep in episodes])) if episodes else 0.0
    m_cost = float(np.mean([ep.total_model_cost for ep in episodes])) if episodes else 0.0
    t_cost = float(np.mean([ep.total_tool_cost for ep in episodes])) if episodes else 0.0
    steps = float(np.mean([ep.num_steps for ep in episodes])) if episodes else 0.0
    saving = 100.0 * (1.0 - cost / ref_cost) if ref_cost > 0 else 0.0
    tc = compute_tc_ece(episodes, n_bins=8, use_calibrated=True)
    return {
        "success": float(succ),
        "total_cost": cost,
        "model_cost": m_cost,
        "tool_cost": t_cost,
        "saving_pct": float(saving),
        "mean_steps": steps,
        "tc_ece": tc["tc_ece"],
        "early_gap": tc["early_signed_gap"],
        "late_gap": tc["late_signed_gap"],
    }


def load_endpoints_config(path: str) -> Dict[str, EndpointConfig]:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    eps = raw.get("endpoints", {})
    out: Dict[str, EndpointConfig] = {}
    for model_name, cfg in eps.items():
        out[model_name] = EndpointConfig(
            model_name=model_name,
            api_model_id=str(cfg["api_model_id"]),
            base_url=str(cfg["base_url"]),
            api_key_env=str(cfg.get("api_key_env", "DEEPSEEK_API_KEY")),
            supports_logprobs=bool(cfg.get("supports_logprobs", True)),
            temperature=float(cfg.get("temperature", 0.0)),
            max_tokens=int(cfg.get("max_tokens", 256)),
            timeout_s=float(cfg.get("timeout_s", 60.0)),
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate routerkit.agent policies on CostBench.")
    parser.add_argument("--backend", choices=["mock", "openai"], default="mock")
    parser.add_argument("--endpoints-config", type=str, default=os.path.join(REPO_ROOT, "configs", "agent_endpoints.example.toml"))
    parser.add_argument("--train-per-task", type=int, default=20, help="Train queries per task (x6 tasks)")
    parser.add_argument("--test-per-task", type=int, default=20, help="Test queries per task (x6 tasks)")
    parser.add_argument("--refinement-level", type=int, default=2)
    parser.add_argument("--tool-cost-to-usd", type=float, default=0.0002)
    parser.add_argument("--max-queries", type=int, default=0, help="Optional hard cap on total train/test queries (for smoke tests)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=os.path.join(REPO_ROOT, "runs_agent"))
    args = parser.parse_args()

    models = default_model_pool() if args.backend == "mock" else deepseek_two_tier_pool()
    cost_est = UnifiedCostEstimator(
        tool_cost_to_usd=args.tool_cost_to_usd,
        default_cache_hit_ratio=0.70,
        tail_risk_weight=0.25,
    )

    train_queries = sample_balanced_queries("train", args.train_per_task)
    test_queries = sample_balanced_queries("test", args.test_per_task)
    if args.max_queries > 0:
        train_queries = train_queries[: args.max_queries]
        test_queries = test_queries[: args.max_queries]
    train_instances = build_instances(train_queries, args.refinement_level, base_seed=args.seed)
    test_instances = build_instances(test_queries, args.refinement_level, base_seed=args.seed + 10000)

    def _make_backend(seed_offset: int):
        if args.backend == "mock":
            return MockModelBackend(seed=args.seed + seed_offset)
        return OpenAICompatibleBackend(load_endpoints_config(args.endpoints_config))

    # 1. Collect offline training trajectories across tiers on train split only
    train_eps: List[EpisodeRecord] = []
    train_policies = (
        (AlwaysCheapBaseline(cost_est), GreedyToolBaseline(cost_est), AlwaysFrontierBaseline(cost_est))
        if len(models) >= 3
        else (AlwaysCheapBaseline(cost_est), AlwaysFrontierBaseline(cost_est))
    )
    for tier_idx, pol in enumerate(train_policies):
        runner = CostBenchEpisodeRunner(models=models, backend=_make_backend(tier_idx * 100), cost_estimator=cost_est)
        for i, inst in enumerate(train_instances):
            train_eps.append(runner.run_episode(inst, pol, dynamic_mode=None, seed=args.seed + i))

    # 2. Fit monotonic DMLite family (Pareto sweep) and SkillOrchestra strictly on train trajectories
    dm_strict = DMLite(cost_estimator=cost_est, min_confidence=0.80).fit(train_eps)
    dm_mid = DMLite(cost_estimator=cost_est, min_confidence=0.68).fit(train_eps)
    dm_open = DMLite(cost_estimator=cost_est, min_confidence=0.0).fit(train_eps)
    skill_orch = SkillOrchestraBaseline(lam=12.0, cost_estimator=cost_est).fit(train_eps)

    policies: List[Tuple[str, BaseDecisionModel]] = [
        ("AlwaysFrontier", AlwaysFrontierBaseline(cost_est)),
        ("CostUnaware", CostUnawareBaseline(cost_est)),
        ("GreedyTool", GreedyToolBaseline(cost_est)),
        ("SkillOrchestra", skill_orch),
        ("DMLite (conf>=0.80)", dm_strict),
        ("DMLite (conf>=0.68)", dm_mid),
        ("DMLite (open)", dm_open),
        ("AlwaysCheap", AlwaysCheapBaseline(cost_est)),
    ]

    regimes: List[Tuple[str, Optional[str]]] = [
        ("static", None),
        ("cost_change", "cost_change"),
        ("ban_tool", "ban_tool"),
    ]

    lines: List[str] = []
    lines.append(f"# CostBench Agent Evaluation ({args.backend.upper()} backend — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')})")
    lines.append("")
    if args.backend == "mock":
        lines.append("> **PIPELINE / SIMULATOR VERIFICATION ONLY (MockModelBackend):** Zero API cost; verifies math, calibration, cost balance, dynamic shifts, and risk control. Not a real LLM measurement.")
        lines.append("")
    lines.append(
        f"- Train queries: {len(train_instances)} ({args.train_per_task}/task x 6) | "
        f"Test queries: {len(test_instances)} ({args.test_per_task}/task x 6) | "
        f"refinement_level={args.refinement_level} | tool_cost_to_usd={args.tool_cost_to_usd}"
    )
    lines.append("")

    for regime_name, dyn_mode in regimes:
        lines.append(f"## Regime: `{regime_name}`")
        lines.append("")
        lines.append("| Policy | Success | Total Cost ($) | Model ($) | Tool ($) | Saving vs Frontier | Steps | TC-ECE | Early Gap | Late Gap |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        regime_eps: Dict[str, List[EpisodeRecord]] = {}
        ref_cost = 0.0
        for p_idx, (label, pol) in enumerate(policies):
            # Identical backend seed per policy for paired comparison
            runner = CostBenchEpisodeRunner(
                models=models,
                backend=_make_backend(5000),
                cost_estimator=cost_est,
            )
            eps = [
                runner.run_episode(inst, pol, dynamic_mode=dyn_mode, trigger_step=1, seed=args.seed + 9000 + i)
                for i, inst in enumerate(test_instances)
            ]
            regime_eps[label] = eps
            if label == "AlwaysFrontier":
                ref_cost = float(np.mean([e.total_cost for e in eps]))
            st = summarize_episodes(eps, ref_cost=ref_cost)
            lines.append(
                f"| {label} | {100*st['success']:.1f}% | {st['total_cost']:.5f} | "
                f"{st['model_cost']:.5f} | {st['tool_cost']:.5f} | {st['saving_pct']:+.1f}% | "
                f"{st['mean_steps']:.2f} | {st['tc_ece']:.3f} | {st['early_gap']:+.3f} | {st['late_gap']:+.3f} |"
            )

        # Episode-level plug-in betting risk certification (strictly monotonic safest -> cheapest)
        ref_succ = [1.0 if e.task_success else 0.0 for e in regime_eps["AlwaysFrontier"]]
        cand_list = []
        for label in ("AlwaysFrontier", "DMLite (conf>=0.80)", "DMLite (conf>=0.68)", "DMLite (open)"):
            eps = regime_eps[label]
            cand_list.append(
                (label, [1.0 if e.task_success else 0.0 for e in eps], [e.total_cost for e in eps])
            )
        cert = certify_episode_policy(cand_list, ref_succ, tol=0.05, delta=0.10, order_seed=args.seed)
        lines.append("")
        lines.append(
            f"- **Episode-level betting certification** (`tol=5%`, `delta=0.10`, `n={cert.n_calibration}`): "
            f"selected=`{cert.selected_label}`, certified=`{cert.certified}`, "
            f"empirical_loss=`{100*cert.empirical_loss:+.2f}%`, UCB_loss=`{100*cert.ucb_loss:.2f}%`, "
            f"mean_cost=`${cert.mean_cost:.5f}`."
        )
        lines.append("")

    os.makedirs(args.out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(args.out_dir, f"costbench_{args.backend}_{ts}.md")
    if os.path.exists(out_path):
        raise FileExistsError(f"Refusing to overwrite existing result file: {out_path}")
    report = "\n".join(lines) + "\n"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"SAVED: {out_path}")


if __name__ == "__main__":
    main()
