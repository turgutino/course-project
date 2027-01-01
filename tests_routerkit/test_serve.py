"""Unit and end-to-end localhost HTTP tests for routerkit.serve (`routerkit serve`)."""

import threading

import httpx

from routerkit.serve import (
    ProxyRouter,
    TierConfig,
    create_server,
    detect_tool_loop_risk,
    get_builtin_presets,
)


def _make_fake_resp(text: str, logprob: float, prompt_tokens: int = 500, completion_tokens: int = 100):
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
                "logprobs": {
                    "content": [
                        {"token": "{", "logprob": -0.001},
                        {"token": '"answer"', "logprob": -0.001},
                        {"token": ":", "logprob": -0.001},
                        {"token": f'"{text}"', "logprob": logprob},
                        {"token": "}", "logprob": -0.001},
                    ]
                },
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def test_builtin_presets_and_blocked_model_guard():
    presets = get_builtin_presets()
    for name in ("openai", "openrouter", "deepseek", "hybrid-ollama-openai", "hybrid-ollama-deepseek"):
        assert name in presets
        assert len(presets[name]) >= 2

    assert [t.name for t in presets["openai"]] == ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1"]

    blocked_raised = False
    try:
        TierConfig("bad", "deepseek-v4-pro", "https://api.deepseek.com/v1")
    except ValueError:
        blocked_raised = True
    assert blocked_raised is True


def test_proxy_router_keeps_confident_tier0_and_saves_money():
    tiers = get_builtin_presets()["openai"]
    called = []

    def _caller(tier: TierConfig, payload):
        called.append(tier.name)
        return _make_fake_resp("Paris", logprob=-0.05)  # exp(-0.05) ~= 0.951 >= 0.80

    router = ProxyRouter(tiers=tiers, logprob_threshold=0.80, preset_name="openai", upstream_caller=_caller)
    resp, headers = router.route_chat_completion(
        {"model": "routerkit-auto", "messages": [{"role": "user", "content": "Capital of France?"}]}
    )
    assert called == ["gpt-4o-mini"]
    assert headers["X-RouterKit-Selected-Model"] == "gpt-4o-mini"
    assert headers["X-RouterKit-Escalated"] == "false"
    assert float(headers["X-RouterKit-Saved-USD"]) > 0.0
    assert resp["choices"][0]["message"]["content"] == "Paris"


def test_proxy_router_escalates_on_low_semantic_logprob():
    tiers = get_builtin_presets()["openai"]
    called = []

    def _caller(tier: TierConfig, payload):
        called.append(tier.name)
        if tier.name == "gpt-4o-mini":
            return _make_fake_resp("maybe", logprob=-1.2)  # exp(-1.2) ~= 0.30 < 0.80
        return _make_fake_resp("exact_answer", logprob=-0.05)

    router = ProxyRouter(tiers=tiers, logprob_threshold=0.80, preset_name="openai", upstream_caller=_caller)
    resp, headers = router.route_chat_completion(
        {"model": "routerkit-auto", "messages": [{"role": "user", "content": "Hard proof"}]}
    )
    assert called == ["gpt-4o-mini", "gpt-4.1-mini"]
    assert headers["X-RouterKit-Selected-Model"] == "gpt-4.1-mini"
    assert headers["X-RouterKit-Escalated"] == "true"
    assert resp["choices"][0]["message"]["content"] == "exact_answer"


def test_proxy_router_escalates_immediately_on_tool_error_loop():
    msgs = [
        {"role": "user", "content": "Fix bug"},
        {"role": "tool", "content": "Error: command failed with exit code 1"},
        {"role": "tool", "content": "Traceback: invalid argument exception"},
    ]
    risk, reason = detect_tool_loop_risk(msgs)
    assert risk is True and reason == "tool_error_loop"

    tiers = get_builtin_presets()["openai"]
    called = []

    def _caller(tier: TierConfig, payload):
        called.append(tier.name)
        return _make_fake_resp("fixed", logprob=-0.05)

    router = ProxyRouter(tiers=tiers, logprob_threshold=0.80, preset_name="openai", upstream_caller=_caller)
    _, headers = router.route_chat_completion({"model": "routerkit-auto", "messages": msgs})
    assert called == ["gpt-4.1"]  # skipped weak tiers directly to top tier
    assert headers["X-RouterKit-Selected-Model"] == "gpt-4.1"
    assert headers["X-RouterKit-Escalated"] == "true"
    assert headers["X-RouterKit-Reason"] == "tool_error_loop"


def test_proxy_http_server_end_to_end():
    tiers = get_builtin_presets()["openai"]

    def _caller(tier: TierConfig, payload):
        return _make_fake_resp("ok", logprob=-0.05)

    router = ProxyRouter(tiers=tiers, logprob_threshold=0.80, preset_name="openai", upstream_caller=_caller)
    server = create_server(router, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"
        with httpx.Client(trust_env=False, timeout=5.0) as client:
            r_health = client.get(f"{base}/health")
            assert r_health.status_code == 200
            assert r_health.json()["preset"] == "openai"

            r_models = client.get(f"{base}/v1/models")
            assert r_models.status_code == 200
            ids = [m["id"] for m in r_models.json()["data"]]
            assert "routerkit-auto" in ids and "gpt-4o-mini" in ids

            r_chat = client.post(
                f"{base}/v1/chat/completions",
                json={"model": "routerkit-auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_chat.status_code == 200
            assert r_chat.headers["X-RouterKit-Selected-Model"] == "gpt-4o-mini"

            r_stats = client.get(f"{base}/stats")
            assert r_stats.status_code == 200
            st = r_stats.json()
            assert st["total_requests"] == 1
            assert st["net_saved_pct"] > 50.0
    finally:
        server.shutdown()
        server.server_close()
