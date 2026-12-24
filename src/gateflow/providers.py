"""Provider interface, zero-dependency HTTP adapters, and realistic offline simulator."""

from __future__ import annotations

import json
import os
import random
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from .types import (
    Domain,
    GenerationRequest,
    GenerationResponse,
    ModelSpec,
    ToolCall,
)


class ProviderError(RuntimeError):
    """Raised when a model provider fails to generate a response."""


class BaseProvider(ABC):
    """Abstract interface implemented by all GateFlow providers."""

    @abstractmethod
    def generate(
        self,
        spec: ModelSpec,
        request: GenerationRequest,
        sanitized_params: Dict[str, Any],
    ) -> GenerationResponse:
        raise NotImplementedError


def _approx_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.35))


class OpenAICompatibleProvider(BaseProvider):
    """Works with OpenAI, Groq, Together, vLLM, and local Ollama (`/v1/chat/completions`)."""

    def __init__(self, base_url: str, api_key: str = "", timeout_s: float = 45.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s

    def generate(
        self,
        spec: ModelSpec,
        request: GenerationRequest,
        sanitized_params: Dict[str, Any],
    ) -> GenerationResponse:
        import time

        messages = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": request.prompt})

        body: Dict[str, Any] = {
            "model": spec.id,
            "messages": messages,
            "max_tokens": sanitized_params.get("max_tokens", request.max_tokens),
        }
        # Only sent when registry says the model supports temperature!
        if "temperature" in sanitized_params:
            body["temperature"] = sanitized_params["temperature"]
        if sanitized_params.get("response_format") == "json":
            body["response_format"] = {"type": "json_object"}
        if request.tools and spec.supports_tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": {
                            "type": "object",
                            "properties": {
                                k: {"type": v} for k, v in (t.arg_types or {}).items()
                            },
                            "required": t.required_args,
                        },
                    },
                }
                for t in request.tools
            ]

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")[:300]
            raise ProviderError(f"{spec.provider} HTTP {exc.code}: {detail}") from exc
        except Exception as exc:
            raise ProviderError(f"{spec.provider} request failed: {exc}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        choice = (payload.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        text = msg.get("content") or ""
        usage = payload.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or _approx_tokens(request.prompt))
        out_tok = int(usage.get("completion_tokens") or _approx_tokens(text))

        tool_calls: List[ToolCall] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                args = {}
            tool_calls.append(ToolCall(name=fn.get("name", ""), arguments=args))

        return GenerationResponse(
            model_id=spec.id,
            provider=spec.provider,
            text=text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=round(latency_ms, 1),
            cost_usd=spec.estimate_cost(in_tok, out_tok),
            tool_calls=tool_calls,
            finish_reason=choice.get("finish_reason") or "stop",
            raw_params_sent=sanitized_params,
        )


class SimulatedProvider(BaseProvider):
    """Deterministic zero-key simulator modeling realistic LLM tier behaviors.

    Tier 0 (local 7B): ultra-cheap & fast, great on simple Q&A, frequently drops
      schema keys, hallucinates tools, or writes buggy Python on complex prompts.
    Tier 1 (fast mid-tier): cheap & capable on routine code/math/JSON, occasionally
      misses hard reasoning or strict multi-constraint tool/schema requirements.
    Tier 2 (flagship): expensive & slower, very high structural and reasoning accuracy.
    """

    # Realistic base success probability per (domain, tier) before complexity penalty
    _BASE_RELIABILITY: Dict[Domain, Dict[int, float]] = {
        "simple": {0: 0.92, 1: 0.98, 2: 0.995},
        "json": {0: 0.48, 1: 0.86, 2: 0.98},
        "math": {0: 0.45, 1: 0.82, 2: 0.97},
        "code": {0: 0.42, 1: 0.80, 2: 0.97},
        "tool_use": {0: 0.30, 1: 0.78, 2: 0.97},
        "reasoning": {0: 0.18, 1: 0.52, 2: 0.95},
    }

    def __init__(self, seed: Optional[int] = 42, simulate_domain_hint: bool = True) -> None:
        self._rng = random.Random(seed)
        self.simulate_domain_hint = simulate_domain_hint

    def reseed(self, seed: int) -> None:
        self._rng.seed(seed)

    def _infer_domain(self, request: GenerationRequest) -> Domain:
        from .classifier import classify_request

        return request.metadata.get("domain") or classify_request(request)[0]

    def _infer_complexity(self, request: GenerationRequest) -> float:
        from .classifier import classify_request

        if "complexity" in request.metadata:
            return float(request.metadata["complexity"])
        return classify_request(request)[1]

    def _make_valid_json(self, schema: Dict[str, Any], prompt: str) -> str:
        props = schema.get("properties", {})
        required = list(schema.get("required", list(props.keys())))
        obj: Dict[str, Any] = {}
        for key in set(required) | set(props.keys()):
            ps = props.get(key, {})
            if "enum" in ps and ps["enum"]:
                obj[key] = ps["enum"][0]
            else:
                t = ps.get("type", "string").lower()
                if t in ("int", "integer"):
                    obj[key] = 42
                elif t in ("float", "number"):
                    obj[key] = 3.14
                elif t in ("bool", "boolean"):
                    obj[key] = True
                elif t in ("array", "list"):
                    obj[key] = ["item_a", "item_b"]
                elif t in ("object", "dict"):
                    obj[key] = {"status": "ok"}
                else:
                    obj[key] = f"extracted_{key}"
        return json.dumps(obj, indent=2)

    def _make_broken_json(self, schema: Dict[str, Any]) -> str:
        # Either invalid JSON syntax OR missing a required key (classic #199 failure!)
        if self._rng.random() < 0.5:
            return '{"result": "partial", "confidence": 0.91'  # unclosed brace
        required = list(schema.get("required", []))
        if required:
            props = {k: "ok" for k in required[1:]}
            return json.dumps(props)
        return json.dumps({"unexpected_field": 123})

    def _make_tool_call(self, request: GenerationRequest, valid: bool) -> List[ToolCall]:
        tool = request.tools[0]
        if valid:
            args: Dict[str, Any] = {}
            for arg in tool.required_args:
                t = tool.arg_types.get(arg, "string").lower()
                if t in ("int", "integer"):
                    args[arg] = 5
                elif t in ("float", "number"):
                    args[arg] = 1.5
                elif t in ("bool", "boolean"):
                    args[arg] = True
                else:
                    args[arg] = "sample_value"
            return [ToolCall(name=tool.name, arguments=args)]
        # Realistic failure: hallucinated tool name or missing required argument
        if self._rng.random() < 0.55:
            return [ToolCall(name=f"deprecated_{tool.name}_v0", arguments={})]
        partial = {a: "sample" for a in tool.required_args[1:]}
        return [ToolCall(name=tool.name, arguments=partial)]

    def _extract_topic_words(self, prompt: str) -> str:
        words = [w.strip(".,?!:;()") for w in prompt.split() if len(w) >= 4]
        picked = words[:6] if words else ["topic"]
        return ", ".join(picked)

    def generate(
        self,
        spec: ModelSpec,
        request: GenerationRequest,
        sanitized_params: Dict[str, Any],
    ) -> GenerationResponse:
        domain = self._infer_domain(request)
        complexity = self._infer_complexity(request)
        base = self._BASE_RELIABILITY[domain].get(spec.tier, 0.85)
        # Harder prompts degrade cheaper tiers faster than flagship tiers
        penalty = complexity * {0: 0.35, 1: 0.22, 2: 0.04}.get(spec.tier, 0.1)
        p_success = max(0.05, min(0.99, base - penalty))
        succeeded = self._rng.random() < p_success

        # Simulate realistic latency jitter around registry avg_latency_ms
        jitter = self._rng.uniform(0.75, 1.30)
        latency_ms = round(spec.avg_latency_ms * jitter * (1.0 + complexity * 0.25), 1)
        in_tok = _approx_tokens(request.system + " " + request.prompt) + 18
        topic = self._extract_topic_words(request.prompt)

        tool_calls: List[ToolCall] = []
        finish_reason = "stop"
        if request.tools:
            tool_calls = self._make_tool_call(request, valid=succeeded)
            if succeeded:
                text = f"Calling `{tool_calls[0].name}` to handle {topic}."
                out_tok = 42
            else:
                text = f"Attempting to call `{tool_calls[0].name}` for your request regarding {topic}."
                out_tok = 38
        elif request.json_schema is not None:
            if succeeded:
                text = self._make_valid_json(request.json_schema, request.prompt)
                out_tok = 65
            else:
                text = self._make_broken_json(request.json_schema)
                out_tok = 52
        elif domain == "code":
            if succeeded:
                text = (
                    f"Here is a clean, tested implementation addressing {topic}:\n\n"
                    "```python\n"
                    "def solve(items):\n"
                    "    \"\"\"Handle edge cases and return sorted unique results.\"\"\"\n"
                    "    if not items:\n"
                    "        return []\n"
                    "    return sorted(set(items))\n"
                    "```\n\n"
                    "Complexity: O(n log n) time, O(n) space."
                )
                out_tok = 110 + spec.tier * 35
            else:
                # Realistic Python syntax bug caught by AST hard gate!
                text = (
                    f"Here is a quick draft for {topic}:\n\n"
                    "```python\n"
                    "def solve(items)\n"  # missing colon!
                    "    return [x for x in items]\n"
                    "```"
                )
                out_tok = 85
        else:
            if succeeded:
                detail = {
                    0: f"Concise answer covering {topic}: the core principle is straightforward and resolves the request directly with clear examples.",
                    1: f"Structured explanation covering {topic}: breaking down the requirements, key steps, edge cases, and practical verification so you can apply the solution reliably.",
                    2: f"Comprehensive analysis covering {topic}: evaluating trade-offs, invariants, failure modes, and step-by-step reasoning across all constraints to deliver a rigorous final answer.",
                }.get(spec.tier, f"Answer covering {topic}.")
                text = detail
                out_tok = 90 + spec.tier * 65
            else:
                failure_mode = self._rng.choice(["vague", "truncated", "low_conf"])
                if failure_mode == "vague":
                    text = "Maybe try checking that."
                    out_tok = 12
                elif failure_mode == "truncated":
                    text = f"Starting to analyze {topic} in detail, first consider"
                    finish_reason = "length"
                    out_tok = 180
                else:
                    text = (
                        f"I might be guessing about {topic}, let me repeat: "
                        "it depends it depends it depends it depends it depends it depends."
                    )
                    out_tok = 65

        # Emit synthetic logprobs only when the model supports them
        logprobs: Optional[List[float]] = None
        if spec.supports_logprobs:
            mean_lp = -0.08 if succeeded else -1.15
            count = self._rng.choice([8, 10, 12, 9])  # includes even counts!
            logprobs = [round(min(-0.001, self._rng.gauss(mean_lp, 0.12)), 4) for _ in range(count)]

        cost_usd = spec.estimate_cost(in_tok, out_tok)
        return GenerationResponse(
            model_id=spec.id,
            provider=spec.provider,
            text=text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            tool_calls=tool_calls,
            token_logprobs=logprobs,
            finish_reason=finish_reason,
            raw_params_sent=sanitized_params,
            metadata={"confidence": round(0.88 if succeeded else 0.34, 2), "simulated": True},
        )


def build_default_providers(seed: int = 42) -> Dict[str, BaseProvider]:
    """Use real API keys if configured in env, otherwise fall back cleanly to Simulator."""
    sim = SimulatedProvider(seed=seed)
    providers: Dict[str, BaseProvider] = {}

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        providers["openai"] = OpenAICompatibleProvider(
            os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            api_key=openai_key,
        )
    else:
        providers["openai"] = sim

    ollama_url = os.getenv("OLLAMA_BASE_URL")
    if ollama_url:
        providers["ollama"] = OpenAICompatibleProvider(ollama_url)
    else:
        providers["ollama"] = sim

    providers["anthropic"] = sim
    providers["gemini"] = sim
    return providers
