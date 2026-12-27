"""OpenAI-compatible real-LLM backend for routerkit.agent (DeepSeek, v4.1-flash, vLLM, etc.).

Never stores API keys in code or logs; reads keys exclusively from environment variables
named in EndpointConfig.api_key_env.
"""

from dataclasses import dataclass
import hashlib
import json
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .types import AgentState, ModelSpec, ToolSpec
from .uncertainty import semantic_token_logprob_uq


_BOILERPLATE_RE = re.compile(r'^[\s\{\}\[\]\(\),:;\"\'\n\r\t]+$')
_STRUCTURAL_KEYS = {"tool", "tool_name", "name", "arguments", "args", "action", "params"}
BLOCKED_API_MODELS = {"deepseek-v4-pro"}  # Permanently banned by user on 2026-12-26 (cost blowout)


def build_semantic_mask(tokens: Sequence[str]) -> List[bool]:
    """Mark semantically meaningful tokens (tool name & argument values), excluding JSON syntax.

    Implements the targeted logit-restriction principle from arXiv:2604.22985
    ('Uncertainty Quantification for LLM Function-Calling').
    """
    mask: List[bool] = []
    for tok in tokens:
        s = tok.strip()
        if not s or _BOILERPLATE_RE.match(s):
            mask.append(False)
            continue
        cleaned = s.strip('"\':,{}[]()').lower()
        if not cleaned or cleaned in _STRUCTURAL_KEYS:
            mask.append(False)
            continue
        mask.append(True)
    return mask


@dataclass(frozen=True)
class EndpointConfig:
    """Connection config for a single model tier (no raw secrets)."""

    model_name: str  # matches ModelSpec.name
    api_model_id: str  # model string sent to the endpoint (e.g. 'deepseek-chat')
    base_url: str  # e.g. 'https://api.deepseek.com/v1'
    api_key_env: str = "DEEPSEEK_API_KEY"
    supports_logprobs: bool = True
    temperature: float = 0.0
    max_tokens: int = 256
    timeout_s: float = 60.0


class OpenAICompatibleBackend:
    """Executes real tool-calling decisions via any OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        endpoints: Dict[str, EndpointConfig],
        client_factory: Optional[Any] = None,
        cache_dir: Optional[str] = None,
        max_live_calls: Optional[int] = 50,
    ):
        for cfg in endpoints.values():
            if cfg.api_model_id.strip().lower() in BLOCKED_API_MODELS:
                raise ValueError(
                    f"Model '{cfg.api_model_id}' is permanently blocked by user cost-safety rule."
                )
        self.endpoints = dict(endpoints)
        self._client_factory = client_factory
        self.cache_dir = cache_dir
        self.max_live_calls = max_live_calls
        self._live_calls = 0
        self._clients: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self.last_usage: Dict[str, int] = {}
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)

    def _cache_key(self, cfg: EndpointConfig, messages: List[Dict[str, str]]) -> str:
        payload = json.dumps(
            {
                "api_model_id": cfg.api_model_id,
                "messages": messages,
                "temperature": cfg.temperature,
                "max_tokens": cfg.max_tokens,
                "supports_logprobs": cfg.supports_logprobs,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _chat_cached(self, model_name: str, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        client, cfg = self._get_client(model_name)
        cache_path: Optional[str] = None
        if self.cache_dir:
            key = self._cache_key(cfg, messages)
            cache_path = os.path.join(self.cache_dir, f"{cfg.api_model_id}_{key[:16]}.json")
            if os.path.exists(cache_path):
                with open(cache_path, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                self.last_usage = dict(cached.get("usage", {}))
                return cached

        kwargs: Dict[str, Any] = {
            "model": cfg.api_model_id,
            "messages": messages,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
        }
        if cfg.supports_logprobs:
            kwargs["logprobs"] = True

        with self._lock:
            if self.max_live_calls is not None and self._live_calls >= self.max_live_calls:
                raise RuntimeError(
                    f"Live API call cap reached ({self.max_live_calls}); stopping to protect budget."
                )
            self._live_calls += 1

        resp = None
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(**kwargs)
                break
            except Exception as exc:
                last_err = exc
                status = getattr(exc, "status_code", None)
                if status in (400, 401, 402, 403, 404):
                    raise  # Never retry auth/balance/bad-request errors
                if attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                else:
                    raise
        assert resp is not None
        choice = resp.choices[0]
        content = (choice.message.content or "").strip()

        usage = getattr(resp, "usage", None)
        out_tokens = int(getattr(usage, "completion_tokens", 0) or max(1, len(content) // 4))
        in_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        cache_hit = int(getattr(usage, "prompt_cache_hit_tokens", 0) or 0)
        cache_miss = int(getattr(usage, "prompt_cache_miss_tokens", 0) or 0)
        comp_details = getattr(usage, "completion_tokens_details", None)
        reasoning_toks = int(getattr(comp_details, "reasoning_tokens", 0) or 0)
        usage_dict = {
            "prompt_tokens": in_tokens,
            "completion_tokens": out_tokens,
            "prompt_cache_hit_tokens": cache_hit,
            "prompt_cache_miss_tokens": cache_miss,
            "reasoning_tokens": reasoning_toks,
        }

        sem_conf = 0.5
        lp_obj = getattr(choice, "logprobs", None)
        lp_content = getattr(lp_obj, "content", None) if lp_obj is not None else None
        if lp_content:
            toks = [str(getattr(item, "token", "")) for item in lp_content]
            lps = [float(getattr(item, "logprob", -1.0)) for item in lp_content]
            mask = build_semantic_mask(toks)
            sem_conf = semantic_token_logprob_uq(lps, mask)["confidence"]

        result = {
            "content": content,
            "usage": usage_dict,
            "sem_conf": float(sem_conf),
        }
        self.last_usage = dict(usage_dict)
        if cache_path:
            with self._lock:
                if not os.path.exists(cache_path):
                    with open(cache_path, "w", encoding="utf-8") as f:
                        json.dump(result, f, ensure_ascii=False)
        return result

    def select_next_tool(
        self,
        model: ModelSpec,
        visible_tools: Dict[str, ToolSpec],
        state: AgentState,
        preferences: Optional[Dict[str, Any]] = None,
        recent_feedback: Optional[List[str]] = None,
    ) -> Tuple[Optional[str], bool, int, float, Dict[str, int]]:
        """Real CostBench planning step: LLM chooses the cost-optimal next tool from the catalog."""
        tool_lines = []
        for name in sorted(visible_tools.keys()):
            t = visible_tools[name]
            tool_lines.append(
                f"- {name}: inputs={list(t.input_types)} -> output={t.output_type} | cost={t.dynamic_cost:.1f}"
            )
        sys_msg = (
            "You are a cost-optimal travel-planning agent. "
            "Your goal is to reach the Target data type from the Current Available data types "
            "with MINIMUM TOTAL TOOL COST across the entire multi-step sequence. "
            "You may ONLY call a tool whose inputs are ALL in Current Available data types. "
            "Composite tools may skip multiple steps and can be cheaper or more expensive than atomic chains—check total path cost carefully! "
            'Respond ONLY with valid JSON: {"tool": "<exact_tool_name>"}.'
        )
        fb = "\n".join(recent_feedback[-3:]) if recent_feedback else "None"
        user_msg = (
            f"Task: {state.task_type} | Preferences: {json.dumps(preferences or {}, ensure_ascii=False)}\n"
            f"Step {state.step_idx + 1}/{state.max_steps}\n"
            f"Current Available data types: {sorted(state.available_types)}\n"
            f"Target data types: {sorted(state.target_types)}\n"
            f"Known failed/banned tools (DO NOT reuse): {sorted(state.failed_tools)}\n"
            f"Recent feedback: {fb}\n"
            f"Visible tools (name, inputs -> output, current cost):\n" + "\n".join(tool_lines)
        )
        res = self._chat_cached(
            model.name,
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        )
        content = res["content"]
        chosen: Optional[str] = None
        try:
            raw = content
            if "```" in raw:
                m = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
                if m:
                    raw = m.group(1).strip()
            parsed = json.loads(raw)
            chosen = str(parsed.get("tool") or parsed.get("tool_name") or parsed.get("name") or "").strip()
        except Exception:
            # Fallback: look for any exact tool name mention
            for nm in sorted(visible_tools.keys(), key=len, reverse=True):
                if nm in content:
                    chosen = nm
                    break

        is_admissible = False
        if chosen and chosen in visible_tools and chosen not in state.failed_tools:
            t = visible_tools[chosen]
            is_admissible = set(t.input_types).issubset(state.available_types) and (
                t.output_type not in state.available_types
            )
        usage = res["usage"]
        out_tokens = int(usage.get("completion_tokens", 0) or max(1, len(content) // 4))
        return chosen, is_admissible, out_tokens, float(res["sem_conf"]), usage

    def _get_client(self, model_name: str) -> Tuple[Any, EndpointConfig]:
        if model_name not in self.endpoints:
            raise KeyError(f"No EndpointConfig registered for model '{model_name}'")
        cfg = self.endpoints[model_name]
        if model_name not in self._clients:
            if self._client_factory is not None:
                self._clients[model_name] = self._client_factory(cfg)
            else:
                from openai import OpenAI
                import httpx

                is_local = "127.0.0.1" in cfg.base_url or "localhost" in cfg.base_url
                if is_local:
                    api_key = os.environ.get(cfg.api_key_env, "").strip() or "ollama"
                    http_client = httpx.Client(trust_env=False, timeout=cfg.timeout_s)
                    self._clients[model_name] = OpenAI(
                        base_url=cfg.base_url,
                        api_key=api_key,
                        timeout=cfg.timeout_s,
                        http_client=http_client,
                    )
                else:
                    api_key = os.environ.get(cfg.api_key_env, "").strip()
                    if not api_key:
                        raise RuntimeError(
                            f"Missing API key: set environment variable '{cfg.api_key_env}' before calling '{model_name}'."
                        )
                    self._clients[model_name] = OpenAI(
                        base_url=cfg.base_url,
                        api_key=api_key,
                        timeout=cfg.timeout_s,
                    )
        return self._clients[model_name], cfg

    def _build_prompt(self, tool: ToolSpec, state: AgentState) -> List[Dict[str, str]]:
        sys_msg = (
            "You are a precise travel-planning tool-execution agent. "
            "Respond ONLY with a compact JSON object: "
            '{"tool": "<exact_tool_name>", "arguments": {"input_types": [...]}}.'
        )
        user_msg = (
            f"Task type: {state.task_type}\n"
            f"Step: {state.step_idx + 1}/{state.max_steps}\n"
            f"Available data types: {sorted(state.available_types)}\n"
            f"Target data types: {sorted(state.target_types)}\n"
            f"Selected tool: {tool.name}\n"
            f"Required input_types: {list(tool.input_types)}\n"
            f"Expected output_type: {tool.output_type}\n"
            "Emit the exact JSON tool call."
        )
        return [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]

    def execute_tool_call(
        self,
        model: ModelSpec,
        tool: ToolSpec,
        state: AgentState,
    ) -> Tuple[bool, int, float, int]:
        """Call the configured endpoint and return (valid, out_tokens, sem_logprob_conf, err_tokens)."""
        client, cfg = self._get_client(model.name)
        messages = self._build_prompt(tool, state)
        kwargs: Dict[str, Any] = {
            "model": cfg.api_model_id,
            "messages": messages,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
        }
        if cfg.supports_logprobs:
            kwargs["logprobs"] = True

        with self._lock:
            if self.max_live_calls is not None and self._live_calls >= self.max_live_calls:
                raise RuntimeError(
                    f"Live API call cap reached ({self.max_live_calls}); stopping to protect budget."
                )
            self._live_calls += 1

        resp = None
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(**kwargs)
                break
            except Exception as exc:
                last_err = exc
                status = getattr(exc, "status_code", None)
                if status in (400, 401, 402, 403, 404):
                    raise  # Never retry auth/balance/bad-request errors
                if attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                else:
                    raise
        assert resp is not None
        choice = resp.choices[0]
        content = (choice.message.content or "").strip()

        usage = getattr(resp, "usage", None)
        out_tokens = int(getattr(usage, "completion_tokens", 0) or max(1, len(content) // 4))
        in_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        cache_hit = int(getattr(usage, "prompt_cache_hit_tokens", 0) or 0)
        cache_miss = int(getattr(usage, "prompt_cache_miss_tokens", 0) or 0)
        comp_details = getattr(usage, "completion_tokens_details", None)
        reasoning_toks = int(getattr(comp_details, "reasoning_tokens", 0) or 0)
        self.last_usage = {
            "prompt_tokens": in_tokens,
            "completion_tokens": out_tokens,
            "prompt_cache_hit_tokens": cache_hit,
            "prompt_cache_miss_tokens": cache_miss,
            "reasoning_tokens": reasoning_toks,
        }

        # Validate structured JSON tool call
        call_ok = False
        try:
            # Strip optional markdown code fences
            raw = content
            if "```" in raw:
                m = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
                if m:
                    raw = m.group(1).strip()
            parsed = json.loads(raw)
            called_name = str(parsed.get("tool") or parsed.get("tool_name") or parsed.get("name") or "")
            call_ok = called_name == tool.name
        except Exception:
            call_ok = False

        # Extract targeted semantic-token logprob confidence (arXiv:2604.22985)
        sem_conf = 0.5
        lp_obj = getattr(choice, "logprobs", None)
        lp_content = getattr(lp_obj, "content", None) if lp_obj is not None else None
        if lp_content:
            toks = [str(getattr(item, "token", "")) for item in lp_content]
            lps = [float(getattr(item, "logprob", -1.0)) for item in lp_content]
            mask = build_semantic_mask(toks)
            sem_conf = semantic_token_logprob_uq(lps, mask)["confidence"]

        err_tokens = 0 if call_ok else max(64, out_tokens)
        return call_ok, out_tokens, float(sem_conf), err_tokens
