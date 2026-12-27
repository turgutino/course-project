"""Unit and integration tests for routerkit.agent (High-Level Decision Model)."""

import numpy as np

from routerkit.agent import (
    Action,
    AgentState,
    AlwaysCheapBaseline,
    AlwaysFrontierBaseline,
    BetaBinomialToolTracker,
    CostBenchEpisodeRunner,
    CostUnawareBaseline,
    DMLite,
    EndpointConfig,
    EpisodeRecord,
    GraphFreeToolRegretModel,
    GreedyToolBaseline,
    MockModelBackend,
    ModelSpec,
    OpenAICompatibleBackend,
    PolicyAwareCalibrator,
    SkillOrchestraBaseline,
    StepRecord,
    ToolSpec,
    UnifiedCostEstimator,
    build_semantic_mask,
    certify_episode_policy,
    compute_tc_ece,
    episode_loss_ucb,
    extract_graph_free_tool_features,
    load_costbench_queries,
    semantic_token_logprob_uq,
)
from routerkit.agent.costbench_adapter import build_costbench_instance


def _sample_models():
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


def test_semantic_token_logprob_uq_excludes_json_boilerplate():
    # JSON boilerplate tokens have near-0 logprob; semantic arg tokens have low logprob
    logprobs = [-0.001, -0.001, -1.2, -1.0, -0.001]
    mask = [False, False, True, True, False]
    uq = semantic_token_logprob_uq(logprobs, mask)
    assert abs(uq["mean_logprob"] - (-1.1)) < 1e-9
    assert abs(uq["min_logprob"] - (-1.2)) < 1e-9
    assert uq["n_semantic_tokens"] == 2.0
    assert uq["confidence"] < 0.40  # not inflated by JSON syntax tokens


def test_bayesian_tool_tracker_forgetting_and_ban():
    tr = BetaBinomialToolTracker(alpha0=2.0, beta0=0.5, forgetting=0.85)
    p0 = tr.reliability_mean("tool_a")
    assert p0 > 0.75
    tr.update("tool_a", succeeded=False)
    tr.update("tool_a", succeeded=False)
    p_after_fail = tr.reliability_mean("tool_a")
    assert p_after_fail < p0
    assert tr.reliability_lcb("tool_a", z=1.0) < p_after_fail

    tr.update("tool_a", succeeded=False, banned_observed=True)
    assert tr.reliability_mean("tool_a") == 0.0
    assert tr.reliability_lcb("tool_a") == 0.0


def test_unified_cost_kv_cache_switch_and_dynamic_tool_cost():
    models = _sample_models()
    tools = {
        "search": ToolSpec("search", ("TimeInfo",), "Candidates", dynamic_cost=20.0, schema_tokens=200),
    }
    est = UnifiedCostEstimator(tool_cost_to_usd=0.001, default_cache_hit_ratio=0.75, tail_risk_weight=0.2)

    state_same = AgentState(
        query_id="q1",
        task_type="location",
        step_idx=2,
        max_steps=10,
        remaining_budget=1.0,
        initial_budget=1.0,
        current_model="frontier",
        history_tokens=4000,
    )
    state_switch = AgentState(
        query_id="q1",
        task_type="location",
        step_idx=2,
        max_steps=10,
        remaining_budget=1.0,
        initial_budget=1.0,
        current_model="cheap_8b",
        history_tokens=4000,
    )
    act = Action("tool_call", "frontier", "search")
    c_same = est.estimate(act, state_same, models, tools, action_uncertainty=0.1)
    c_switch = est.estimate(act, state_switch, models, tools, action_uncertainty=0.1)

    assert c_same.switch_penalty_cost == 0.0
    assert c_switch.switch_penalty_cost > 0.0
    assert c_switch.expected_cost > c_same.expected_cost
    assert c_same.schema_token_cost > 0.0

    # Dynamic tool cost shift reflects immediately without retraining
    tools["search"] = ToolSpec("search", ("TimeInfo",), "Candidates", dynamic_cost=50.0, schema_tokens=200)
    c_shifted = est.estimate(act, state_same, models, tools, action_uncertainty=0.1)
    assert c_shifted.tool_execution_cost > c_same.tool_execution_cost


def test_policy_aware_calibrator_and_tc_ece():
    rng = np.random.default_rng(7)
    raw = rng.uniform(0.1, 0.95, size=80)
    # Overconfident raw scores
    outcomes = (rng.random(80) < (raw * 0.7)).astype(float)
    routes = ["cheap_8b:location"] * 40 + ["frontier:location"] * 40
    cal = PolicyAwareCalibrator(min_samples_per_route=15).fit(raw, outcomes, routes)
    p_cal = cal.predict(0.9, "cheap_8b:location")
    assert 0.0 <= p_cal <= 1.0

    # Construct synthetic episode showing late overconfidence
    ep = EpisodeRecord(
        query_id="q1",
        task_type="location",
        policy_name="dm_lite",
        steps=[
            StepRecord(0, Action("tool_call", "cheap_8b", "t1"), 0.5, 0.4, 0.4, 0.01, 0.005, 0.005, 0.0, 0.0, True, True),
            StepRecord(1, Action("tool_call", "cheap_8b", "t2"), 0.9, 0.95, 0.95, 0.01, 0.005, 0.005, 0.0, 0.0, False, False),
        ],
        task_success=False,
    )
    tc = compute_tc_ece([ep], n_bins=5)
    assert tc["tc_ece"] > 0.5
    assert tc["late_signed_gap"] > tc["early_signed_gap"]


def test_episode_level_risk_control_fixed_sequence():
    n = 300
    ref = np.ones(n)
    safe_succ = np.ones(n)
    safe_cost = np.full(n, 0.08)
    mid_succ = np.concatenate([np.ones(n - 3), np.zeros(3)])  # 1% loss -> certifiable at tol=0.05
    mid_cost = np.full(n, 0.04)
    bad_succ = np.concatenate([np.ones(n - 60), np.zeros(60)])  # 20% loss -> rejected
    bad_cost = np.full(n, 0.01)

    res = certify_episode_policy(
        candidates=[
            ("safe", safe_succ, safe_cost),
            ("mid", mid_succ, mid_cost),
            ("bad", bad_succ, bad_cost),
        ],
        ref_success=ref,
        tol=0.05,
        delta=0.1,
        order_seed=0,
    )
    assert res.certified is True
    assert res.selected_label == "mid"
    assert res.ucb_loss <= 0.05
    assert episode_loss_ucb(ref, bad_succ, delta=0.1, order_seed=0) > 0.05


def test_non_idempotent_tool_safety_guard():
    models = _sample_models()
    tools = {
        "pay_booking": ToolSpec(
            "pay_booking",
            ("Ready",),
            "Booked",
            dynamic_cost=10.0,
            is_idempotent=False,
        )
    }
    state = AgentState(
        query_id="q_pay",
        task_type="accommodation",
        step_idx=0,
        max_steps=5,
        remaining_budget=1.0,
        initial_budget=1.0,
        available_types=frozenset({"Ready"}),
        target_types=frozenset({"Booked"}),
    )
    dm = DMLite(min_non_idempotent_conf=0.80, uncertainty_z=0.5)
    out = dm.select_action(state, models, tools, BetaBinomialToolTracker())
    assert out.action.kind == "tool_call"
    # Cheap tier (prior 0.72 * reliability_lcb < 0.80) must be blocked on irreversible tool
    assert out.action.model_name != "cheap_8b"


def test_costbench_real_instance_and_dynamic_shifts():
    queries = load_costbench_queries(split="test", limit=4)
    assert len(queries) == 4
    inst = build_costbench_instance(queries[0], refinement_level=2, tool_creation_seed=42)
    assert inst.optimal_tool_cost > 0
    assert len(inst.optimal_path) >= 1
    assert len(inst.tools) > 0

    models = _sample_models()
    runner = CostBenchEpisodeRunner(models=models, backend=MockModelBackend(seed=123), max_steps=15)

    # Fit DMLite and SkillOrchestra on a few simulated episodes
    dm = DMLite()
    so = SkillOrchestraBaseline(lam=5.0)
    train_eps = [runner.run_episode(inst, AlwaysFrontierBaseline(), seed=i) for i in range(6)]
    dm.fit(train_eps)
    so.fit(train_eps)

    for policy in (dm, so, AlwaysFrontierBaseline(), AlwaysCheapBaseline(), CostUnawareBaseline(), GreedyToolBaseline()):
        ep_static = runner.run_episode(inst, policy, dynamic_mode=None, seed=10)
        assert ep_static.num_steps >= 1
        assert ep_static.total_cost >= 0.0

    ep_cost = runner.run_episode(inst, dm, dynamic_mode="cost_change", trigger_step=1, seed=11)
    assert ep_cost.blocking_events == 1

    ep_ban = runner.run_episode(inst, dm, dynamic_mode="ban_tool", trigger_step=1, seed=12)
    assert ep_ban.blocking_events == 1


def test_openai_backend_semantic_mask_and_fake_client():
    import types

    toks = ["{", '"tool"', ":", '"Search_Location"', ",", '"arguments"', ":", "{", "}", "}"]
    mask = build_semantic_mask(toks)
    assert mask == [False, False, False, True, False, False, False, False, False, False]

    def _fake_client_factory(cfg):
        class _Completions:
            def create(self, **kwargs):
                lp_items = [
                    types.SimpleNamespace(token=t, logprob=-0.01 if not m else -0.25)
                    for t, m in zip(toks, mask)
                ]
                choice = types.SimpleNamespace(
                    message=types.SimpleNamespace(content='{"tool": "Search_Location", "arguments": {}}'),
                    logprobs=types.SimpleNamespace(content=lp_items),
                )
                usage = types.SimpleNamespace(prompt_tokens=120, completion_tokens=18)
                return types.SimpleNamespace(choices=[choice], usage=usage)

        return types.SimpleNamespace(chat=types.SimpleNamespace(completions=_Completions()))

    cfg = EndpointConfig(
        model_name="deepseek_v41_flash",
        api_model_id="deepseek-v4.1-flash",
        base_url="https://api.deepseek.com/v1",
    )
    backend = OpenAICompatibleBackend({"deepseek_v41_flash": cfg}, client_factory=_fake_client_factory)
    model = _sample_models()["deepseek_v41_flash"]
    tool = ToolSpec("Search_Location", ("TimeInfo",), "Candidates", dynamic_cost=15.0)
    state = AgentState("q1", "location", 0, 5, 1.0, 1.0, available_types=frozenset({"TimeInfo"}))

    ok, out_toks, sem_conf, err_toks = backend.execute_tool_call(model, tool, state)
    assert ok is True
    assert out_toks == 18
    assert err_toks == 0
    assert abs(sem_conf - float(np.exp(-0.25))) < 1e-6


def test_openai_backend_select_next_tool_and_disk_cache():
    import tempfile
    import types

    calls = {"n": 0}
    toks = ["{", '"tool"', ":", '"Search_Location"', "}"]

    def _fake_client_factory(cfg):
        class _Completions:
            def create(self, **kwargs):
                calls["n"] += 1
                lp_items = [types.SimpleNamespace(token=t, logprob=-0.2) for t in toks]
                choice = types.SimpleNamespace(
                    message=types.SimpleNamespace(content='{"tool": "Search_Location"}'),
                    logprobs=types.SimpleNamespace(content=lp_items),
                )
                usage = types.SimpleNamespace(prompt_tokens=90, completion_tokens=12)
                return types.SimpleNamespace(choices=[choice], usage=usage)

        return types.SimpleNamespace(chat=types.SimpleNamespace(completions=_Completions()))

    cfg = EndpointConfig("deepseek_v41_flash", "deepseek-flash", "https://api.deepseek.com/v1")
    model = _sample_models()["deepseek_v41_flash"]
    tools = {
        "Search_Location": ToolSpec("Search_Location", ("TimeInfo",), "Candidates", dynamic_cost=15.0),
        "Expensive_Tool": ToolSpec("Expensive_Tool", ("TimeInfo",), "Candidates", dynamic_cost=40.0),
    }
    state = AgentState("q1", "location", 0, 5, 1.0, 1.0, available_types=frozenset({"TimeInfo"}))

    with tempfile.TemporaryDirectory() as tmp:
        backend = OpenAICompatibleBackend({"deepseek_v41_flash": cfg}, client_factory=_fake_client_factory, cache_dir=tmp)
        chosen1, adm1, out1, conf1, _ = backend.select_next_tool(model, tools, state)
        chosen2, adm2, out2, conf2, _ = backend.select_next_tool(model, tools, state)
        assert chosen1 == "Search_Location" and adm1 is True and out1 == 12
        assert chosen2 == chosen1 and adm2 == adm1 and abs(conf1 - conf2) < 1e-9
        assert calls["n"] == 1  # second call served from disk cache!


def test_graph_free_tool_regret_model_no_dijkstra():
    tracker = BetaBinomialToolTracker()
    cheap = ToolSpec("Cheap_Comp", ("A",), "C", dynamic_cost=10.0, is_composite=True, step_span=2)
    exp = ToolSpec("Exp_Single", ("A",), "B", dynamic_cost=45.0, is_composite=False, step_span=1)
    admissible = [cheap, exp]
    state = AgentState("q_gf", "location", 0, 5, 1.0, 1.0, available_types=frozenset({"A"}), target_types=frozenset({"C"}))

    f_cheap = extract_graph_free_tool_features(cheap, admissible, state, tracker)
    f_exp = extract_graph_free_tool_features(exp, admissible, state, tracker)
    assert f_cheap.shape == (10,)
    assert np.all(np.isfinite(f_cheap)) and np.all(np.isfinite(f_exp))

    # Build small synthetic offline dataset (optimal=0 for cheap composite, suboptimal=1 for expensive)
    X = np.vstack([f_cheap, f_exp] * 25)
    y = np.array([0, 1] * 25, dtype=int)
    model = GraphFreeToolRegretModel(random_state=0).fit(X, y)

    p_cheap = model.predict_suboptimal_prob(cheap, admissible, state, tracker)
    p_exp = model.predict_suboptimal_prob(exp, admissible, state, tracker)
    assert p_cheap < p_exp
    best = model.pick_best_tool(admissible, state, tracker)
    assert best is not None and best.name == "Cheap_Comp"
