"""Core data types for GateFlow."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional

Domain = Literal["simple", "code", "math", "json", "tool_use", "reasoning"]
Strategy = Literal["speculative", "adaptive", "direct"]


@dataclass
class ToolSpec:
    """Definition of an allowed tool and its required arguments."""

    name: str
    description: str = ""
    required_args: List[str] = field(default_factory=list)
    arg_types: Dict[str, str] = field(default_factory=dict)  # e.g. {"limit": "int"}


@dataclass
class ToolCall:
    """A tool call emitted by a model."""

    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelSpec:
    """Capability and pricing specification for a model."""

    id: str
    provider: str
    tier: int  # 0=local/tiny, 1=fast/mid, 2=flagship
    input_cost_per_1m: float
    output_cost_per_1m: float
    avg_latency_ms: float = 500.0
    max_output_tokens: int = 8192
    supports_temperature: bool = True
    supports_logprobs: bool = False
    supports_tools: bool = True
    supports_json_mode: bool = True
    local: bool = False
    deprecated: bool = False
    sunset_date: Optional[str] = None

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            (input_tokens / 1_000_000.0) * self.input_cost_per_1m
            + (output_tokens / 1_000_000.0) * self.output_cost_per_1m
        )


@dataclass
class GenerationRequest:
    """A normalized generation request passed to providers."""

    prompt: str
    system: str = ""
    temperature: Optional[float] = 0.2
    max_tokens: int = 1024
    json_schema: Optional[Dict[str, Any]] = None
    tools: List[ToolSpec] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationResponse:
    """A normalized response returned from a provider."""

    model_id: str
    provider: str
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    tool_calls: List[ToolCall] = field(default_factory=list)
    token_logprobs: Optional[List[float]] = None
    finish_reason: str = "stop"
    raw_params_sent: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GateResult:
    """Result of a single hard gate or soft scorer check."""

    name: str
    kind: Literal["hard", "soft"]
    passed: bool
    score: float  # 0.0 - 1.0
    reason: str = ""


@dataclass
class ValidationReport:
    """Combined two-stage validation report.

    Unlike naive weighted-average validators, `passed` is True ONLY when:
      1. EVERY hard gate passes (cannot be compensated by soft scores), AND
      2. The weighted soft score meets `soft_threshold`.
    """

    passed: bool
    hard_passed: bool
    soft_score: float
    soft_threshold: float
    failed_hard_gates: List[str] = field(default_factory=list)
    checks: List[GateResult] = field(default_factory=list)
    summary: str = ""


@dataclass
class AttemptRecord:
    """Audit record for one model attempt inside a cascade."""

    step: int
    model_id: str
    provider: str
    tier: int
    latency_ms: float
    cost_usd: float
    input_tokens: int
    output_tokens: int
    validation: Optional[ValidationReport] = None
    error: Optional[str] = None
    skipped: bool = False
    skip_reason: str = ""
    text_preview: str = ""


@dataclass
class CascadeResult:
    """Final outcome of running a prompt through GateFlow."""

    prompt: str
    domain: Domain
    complexity: float
    strategy: Strategy
    final_model: str
    final_provider: str
    final_tier: int
    text: str
    tool_calls: List[ToolCall]
    total_cost_usd: float
    total_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    escalations: int
    baseline_cost_usd: float
    savings_usd: float
    savings_pct: float
    passed_validation: bool
    validation: Optional[ValidationReport]
    attempts: List[AttemptRecord] = field(default_factory=list)
    policy_note: str = ""
    budget_exceeded: bool = False


CustomGate = Callable[[GenerationRequest, GenerationResponse], GateResult]
