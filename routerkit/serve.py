"""OpenAI-compatible High-Level Decision Model HTTP Proxy (`routerkit serve`).

Drop-in local proxy for any OpenAI-compatible agent/SDK (Cursor, LangChain, CrewAI,
OpenAI Python SDK, custom MCP agents). Supports multi-model pools on a single API key
(e.g., OpenAI, OpenRouter, DeepSeek) as well as Hybrid Edge (Ollama) -> Cloud setups.

Endpoints:
  - GET  /health
  - GET  /v1/models
  - GET  /stats
  - POST /v1/chat/completions
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
import time
import tomllib
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

from .agent.openai_backend import BLOCKED_API_MODELS, build_semantic_mask
from .agent.uncertainty import semantic_token_logprob_uq


@dataclass(frozen=True)
class TierConfig:
    """One model tier in the routing pool (ordered cheapest -> most capable)."""

    name: str
    api_model_id: str
    base_url: str
    api_key_env: str = "OPENAI_API_KEY"
    input_price_per_1m: float = 0.15
    output_price_per_1m: float = 0.60
    supports_logprobs: bool = True
    timeout_s: float = 60.0

    def __post_init__(self) -> None:
        if self.api_model_id in BLOCKED_API_MODELS:
            raise ValueError(
                f"Model '{self.api_model_id}' is permanently blocked for cost safety."
            )


def get_builtin_presets() -> Dict[str, List[TierConfig]]:
    """Built-in multi-model presets usable out of the box with a single API key."""
    return {
        "openai": [
            TierConfig(
                name="gpt-4o-mini",
                api_model_id="gpt-4o-mini",
                base_url="https://api.openai.com/v1",
                api_key_env="OPENAI_API_KEY",
                input_price_per_1m=0.15,
                output_price_per_1m=0.60,
                supports_logprobs=True,
            ),
            TierConfig(
                name="gpt-4.1-mini",
                api_model_id="gpt-4.1-mini",
                base_url="https://api.openai.com/v1",
                api_key_env="OPENAI_API_KEY",
                input_price_per_1m=0.40,
                output_price_per_1m=1.60,
                supports_logprobs=True,
            ),
            TierConfig(
                name="gpt-4.1",
                api_model_id="gpt-4.1",
                base_url="https://api.openai.com/v1",
                api_key_env="OPENAI_API_KEY",
                input_price_per_1m=2.00,
                output_price_per_1m=8.00,
                supports_logprobs=True,
            ),
        ],
        "openrouter": [
            TierConfig(
                name="deepseek-chat",
                api_model_id="deepseek/deepseek-chat",
                base_url="https://openrouter.ai/api/v1",
                api_key_env="OPENROUTER_API_KEY",
                input_price_per_1m=0.14,
                output_price_per_1m=0.28,
                supports_logprobs=True,
            ),
            TierConfig(
                name="gpt-4.1-mini",
                api_model_id="openai/gpt-4.1-mini",
                base_url="https://openrouter.ai/api/v1",
                api_key_env="OPENROUTER_API_KEY",
                input_price_per_1m=0.40,
                output_price_per_1m=1.60,
                supports_logprobs=True,
            ),
            TierConfig(
                name="gpt-4.1",
                api_model_id="openai/gpt-4.1",
                base_url="https://openrouter.ai/api/v1",
                api_key_env="OPENROUTER_API_KEY",
                input_price_per_1m=2.00,
                output_price_per_1m=8.00,
                supports_logprobs=True,
            ),
        ],
        "deepseek": [
            TierConfig(
                name="deepseek-flash",
                api_model_id="deepseek-flash",
                base_url="https://api.deepseek.com/v1",
                api_key_env="DEEPSEEK_API_KEY",
                input_price_per_1m=0.14,
                output_price_per_1m=0.28,
                supports_logprobs=True,
            ),
            TierConfig(
                name="deepseek-chat",
                api_model_id="deepseek-chat",
                base_url="https://api.deepseek.com/v1",
                api_key_env="DEEPSEEK_API_KEY",
                input_price_per_1m=0.27,
                output_price_per_1m=1.10,
                supports_logprobs=True,
            ),
        ],
        "hybrid-ollama-openai": [
            TierConfig(
                name="ollama-qwen25-1.5b",
                api_model_id="qwen25-1.5b",
                base_url="http://127.0.0.1:11434/v1",
                api_key_env="OLLAMA_API_KEY",
                input_price_per_1m=0.005,
                output_price_per_1m=0.015,
                supports_logprobs=True,
            ),
            TierConfig(
                name="gpt-4.1-mini",
                api_model_id="gpt-4.1-mini",
                base_url="https://api.openai.com/v1",
                api_key_env="OPENAI_API_KEY",
                input_price_per_1m=0.40,
                output_price_per_1m=1.60,
                supports_logprobs=True,
            ),
            TierConfig(
                name="gpt-4.1",
                api_model_id="gpt-4.1",
                base_url="https://api.openai.com/v1",
                api_key_env="OPENAI_API_KEY",
                input_price_per_1m=2.00,
                output_price_per_1m=8.00,
                supports_logprobs=True,
            ),
        ],
        "hybrid-ollama-deepseek": [
            TierConfig(
                name="ollama-qwen25-1.5b",
                api_model_id="qwen25-1.5b",
                base_url="http://127.0.0.1:11434/v1",
                api_key_env="OLLAMA_API_KEY",
                input_price_per_1m=0.005,
                output_price_per_1m=0.015,
                supports_logprobs=True,
            ),
            TierConfig(
                name="deepseek-flash",
                api_model_id="deepseek-flash",
                base_url="https://api.deepseek.com/v1",
                api_key_env="DEEPSEEK_API_KEY",
                input_price_per_1m=0.14,
                output_price_per_1m=0.28,
                supports_logprobs=True,
            ),
        ],
    }


def load_tiers_from_toml(path: str) -> List[TierConfig]:
    """Load ordered model tiers from a user TOML config file."""
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    tiers: List[TierConfig] = []
    for name, cfg in raw.get("endpoints", {}).items():
        tiers.append(
            TierConfig(
                name=name,
                api_model_id=str(cfg["api_model_id"]),
                base_url=str(cfg["base_url"]),
                api_key_env=str(cfg.get("api_key_env", "OPENAI_API_KEY")),
                input_price_per_1m=float(cfg.get("input_price_per_1m", 0.15)),
                output_price_per_1m=float(cfg.get("output_price_per_1m", 0.60)),
                supports_logprobs=bool(cfg.get("supports_logprobs", True)),
                timeout_s=float(cfg.get("timeout_s", 60.0)),
            )
        )
    if not tiers:
        raise ValueError(f"No [endpoints.*] entries found in {path}")
    # Order cheapest -> most expensive by blended per-1M price
    tiers.sort(key=lambda t: t.input_price_per_1m + t.output_price_per_1m)
    return tiers


def detect_tool_loop_risk(messages: List[Dict[str, Any]]) -> Tuple[bool, str]:
    """Detect error-token buildup or repeated identical tool calls in recent trajectory."""
    if not messages:
        return False, "clean"

    recent = messages[-8:]
    error_hits = 0
    tool_signatures: List[str] = []

    for msg in recent:
        role = str(msg.get("role", ""))
        content = str(msg.get("content") or "")
        low = content.lower()
        if role == "tool" and any(
            kw in low for kw in ("error", "exception", "traceback", "failed", "invalid", "banned", "timeout")
        ):
            error_hits += 1
        if role == "assistant" and isinstance(msg.get("tool_calls"), list):
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                sig = f"{fn.get('name', '')}:{fn.get('arguments', '')}"
                tool_signatures.append(sig)

    if error_hits >= 2:
        return True, "tool_error_loop"
    if tool_signatures:
        top_sig, top_cnt = Counter(tool_signatures).most_common(1)[0]
        if top_cnt >= 2 and top_sig != ":":
            return True, "repeated_tool_call_loop"
    return False, "clean"


def extract_response_confidence(resp_json: Dict[str, Any]) -> float:
    """Extract semantic-token logprob confidence from an OpenAI-format completion response."""
    choices = resp_json.get("choices") or []
    if not choices:
        return 0.5
    lp_obj = choices[0].get("logprobs")
    if isinstance(lp_obj, dict) and isinstance(lp_obj.get("content"), list) and lp_obj["content"]:
        tokens = [str(item.get("token", "")) for item in lp_obj["content"]]
        logprobs = [float(item.get("logprob", -0.5)) for item in lp_obj["content"]]
        mask = build_semantic_mask(tokens)
        uq = semantic_token_logprob_uq(logprobs, mask)
        return float(uq["confidence"])
    return 0.85


def estimate_usage_cost_usd(tier: TierConfig, usage: Dict[str, Any]) -> float:
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", 0))
    return (
        prompt_tokens * tier.input_price_per_1m
        + completion_tokens * tier.output_price_per_1m
    ) / 1e6


def _is_localhost_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def default_upstream_caller(tier: TierConfig, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Call an OpenAI-compatible /chat/completions endpoint via httpx."""
    url = tier.base_url.rstrip("/") + "/chat/completions"
    api_key = os.getenv(tier.api_key_env, "")
    if not api_key and _is_localhost_url(tier.base_url):
        api_key = "ollama"
    if not api_key:
        raise RuntimeError(f"Missing environment variable '{tier.api_key_env}' for tier '{tier.name}'")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    trust_env = not _is_localhost_url(tier.base_url)
    with httpx.Client(timeout=tier.timeout_s, trust_env=trust_env) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        return resp.json()


@dataclass
class ProxyStats:
    total_requests: int = 0
    escalated_requests: int = 0
    total_cost_usd: float = 0.0
    baseline_top_tier_usd: float = 0.0
    model_counts: Dict[str, int] = field(default_factory=dict)
    reason_counts: Dict[str, int] = field(default_factory=dict)

    def snapshot(self) -> Dict[str, Any]:
        saved_usd = max(0.0, self.baseline_top_tier_usd - self.total_cost_usd)
        saved_pct = (
            100.0 * (1.0 - self.total_cost_usd / self.baseline_top_tier_usd)
            if self.baseline_top_tier_usd > 0
            else 0.0
        )
        return {
            "total_requests": self.total_requests,
            "escalated_requests": self.escalated_requests,
            "escalation_rate_pct": round(
                100.0 * self.escalated_requests / max(1, self.total_requests), 2
            ),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "baseline_top_tier_usd": round(self.baseline_top_tier_usd, 6),
            "net_saved_usd": round(saved_usd, 6),
            "net_saved_pct": round(saved_pct, 2),
            "model_counts": dict(self.model_counts),
            "reason_counts": dict(self.reason_counts),
        }


class ProxyRouter:
    """Multi-tier High-Level Decision Model router for live OpenAI-compatible traffic."""

    def __init__(
        self,
        tiers: List[TierConfig],
        logprob_threshold: float = 0.80,
        preset_name: str = "custom",
        upstream_caller: Optional[Callable[[TierConfig, Dict[str, Any]], Dict[str, Any]]] = None,
    ):
        if not tiers:
            raise ValueError("ProxyRouter requires at least one TierConfig")
        self.tiers = list(tiers)
        self.logprob_threshold = float(logprob_threshold)
        self.preset_name = preset_name
        self.upstream_caller = upstream_caller or default_upstream_caller
        self._lock = threading.Lock()
        self.stats = ProxyStats()

    def _find_explicit_tier(self, model_name: str) -> Optional[TierConfig]:
        for t in self.tiers:
            if model_name in (t.name, t.api_model_id):
                return t
        return None

    def route_chat_completion(
        self,
        request_body: Dict[str, Any],
        force_tier_idx: Optional[int] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, str]]:
        """Execute multi-tier cost- and uncertainty-aware routing for one request."""
        requested_model = str(request_body.get("model") or "routerkit-auto")
        messages = request_body.get("messages") or []
        top_tier = self.tiers[-1]

        # Direct pass-through if user explicitly requests a specific tier model
        explicit = self._find_explicit_tier(requested_model)
        if explicit is not None and requested_model != "routerkit-auto":
            payload = dict(request_body)
            payload["model"] = explicit.api_model_id
            resp = self.upstream_caller(explicit, payload)
            usage = resp.get("usage") or {}
            cost = estimate_usage_cost_usd(explicit, usage)
            base_cost = estimate_usage_cost_usd(top_tier, usage)
            conf = extract_response_confidence(resp)
            self._record(explicit.name, False, "explicit_model", cost, base_cost)
            return resp, {
                "X-RouterKit-Selected-Model": explicit.name,
                "X-RouterKit-Confidence": f"{conf:.4f}",
                "X-RouterKit-Escalated": "false",
                "X-RouterKit-Reason": "explicit_model",
                "X-RouterKit-Cost-USD": f"{cost:.6f}",
                "X-RouterKit-Saved-USD": f"{max(0.0, base_cost - cost):.6f}",
            }

        # Check trajectory tool-loop / error buildup before calling Tier 0
        loop_risk, loop_reason = detect_tool_loop_risk(messages)
        start_idx = 0
        if force_tier_idx is not None:
            start_idx = max(0, min(len(self.tiers) - 1, int(force_tier_idx)))
        elif loop_risk and len(self.tiers) > 1:
            # Skip weakest tier immediately when agent is stuck in a tool/error loop
            start_idx = len(self.tiers) - 1

        accumulated_cost = 0.0
        escalated = start_idx > 0
        final_reason = loop_reason if (loop_risk and start_idx > 0) else "tier0_confident"
        final_resp: Optional[Dict[str, Any]] = None
        final_tier: TierConfig = self.tiers[start_idx]
        final_conf = 0.5
        last_err: Optional[Exception] = None

        for idx in range(start_idx, len(self.tiers)):
            tier = self.tiers[idx]
            payload = dict(request_body)
            payload["model"] = tier.api_model_id
            payload["stream"] = False
            if tier.supports_logprobs and "logprobs" not in payload:
                payload["logprobs"] = True

            try:
                resp = self.upstream_caller(tier, payload)
            except Exception as exc:
                last_err = exc
                escalated = True
                final_reason = f"tier{idx}_error_fallback"
                continue

            usage = resp.get("usage") or {}
            accumulated_cost += estimate_usage_cost_usd(tier, usage)
            conf = extract_response_confidence(resp)
            final_resp = resp
            final_tier = tier
            final_conf = conf

            is_last = idx == len(self.tiers) - 1
            if is_last:
                if idx > 0 and final_reason == "tier0_confident":
                    final_reason = "escalated_top_tier"
                break

            if conf >= self.logprob_threshold:
                final_reason = f"tier{idx}_confident"
                break

            # Escalate to next tier due to low semantic logprob confidence
            escalated = True
            final_reason = "low_semantic_logprob"

        if final_resp is None:
            raise RuntimeError(f"All model tiers failed; last error: {last_err}")

        final_usage = final_resp.get("usage") or {}
        baseline_cost = estimate_usage_cost_usd(top_tier, final_usage)
        saved_usd = max(0.0, baseline_cost - accumulated_cost)
        self._record(final_tier.name, escalated, final_reason, accumulated_cost, baseline_cost)

        headers = {
            "X-RouterKit-Selected-Model": final_tier.name,
            "X-RouterKit-Confidence": f"{final_conf:.4f}",
            "X-RouterKit-Escalated": "true" if escalated else "false",
            "X-RouterKit-Reason": final_reason,
            "X-RouterKit-Cost-USD": f"{accumulated_cost:.6f}",
            "X-RouterKit-Saved-USD": f"{saved_usd:.6f}",
        }
        return final_resp, headers

    def _record(
        self,
        model_name: str,
        escalated: bool,
        reason: str,
        cost_usd: float,
        baseline_usd: float,
    ) -> None:
        with self._lock:
            self.stats.total_requests += 1
            if escalated:
                self.stats.escalated_requests += 1
            self.stats.total_cost_usd += cost_usd
            self.stats.baseline_top_tier_usd += baseline_usd
            self.stats.model_counts[model_name] = self.stats.model_counts.get(model_name, 0) + 1
            self.stats.reason_counts[reason] = self.stats.reason_counts.get(reason, 0) + 1


def create_server(
    router: ProxyRouter,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create an OpenAI-compatible ThreadingHTTPServer backed by ProxyRouter."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # quiet by default; telemetry exposed via /stats

        def _send_json(
            self,
            status: int,
            body: Dict[str, Any],
            extra_headers: Optional[Dict[str, str]] = None,
        ) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "preset": router.preset_name,
                        "models": [t.name for t in router.tiers],
                        "logprob_threshold": router.logprob_threshold,
                    },
                )
            elif path == "/v1/models":
                now = int(time.time())
                data = [{"id": "routerkit-auto", "object": "model", "created": now, "owned_by": "routerkit"}]
                for t in router.tiers:
                    data.append({"id": t.name, "object": "model", "created": now, "owned_by": "routerkit"})
                self._send_json(200, {"object": "list", "data": data})
            elif path == "/stats":
                self._send_json(200, router.stats.snapshot())
            else:
                self._send_json(404, {"error": {"message": f"Unknown path: {path}"}})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": f"Unknown path: {path}"}})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req_body = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}"}})
                return

            force_hdr = self.headers.get("X-RouterKit-Force-Tier")
            force_tier = int(force_hdr) if (force_hdr is not None and force_hdr.isdigit()) else None

            try:
                resp_body, extra_headers = router.route_chat_completion(req_body, force_tier_idx=force_tier)
                self._send_json(200, resp_body, extra_headers=extra_headers)
            except Exception as exc:
                self._send_json(502, {"error": {"message": str(exc)}})

    return ThreadingHTTPServer((host, port), _Handler)
