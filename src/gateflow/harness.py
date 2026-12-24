"""Scoped execution harness for budget, latency, policy, and audit tracing."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .types import CascadeResult

_ACTIVE_SESSION: ContextVar[Optional["RunSession"]] = ContextVar(
    "gateflow_active_session", default=None
)


@dataclass
class RunPolicy:
    """Hard runtime guardrails enforced across a scoped session."""

    budget_usd: Optional[float] = None
    max_latency_ms: Optional[float] = None
    max_escalations: Optional[int] = None
    allow_providers: Optional[List[str]] = None
    local_only: bool = False


@dataclass
class RunSession:
    """Tracks costs, escalations, and decision traces inside `with gateflow.run():`."""

    policy: RunPolicy
    results: List[CascadeResult] = field(default_factory=list)
    _token: Any = field(default=None, repr=False)

    def __enter__(self) -> "RunSession":
        self._token = _ACTIVE_SESSION.set(self)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._token is not None:
            _ACTIVE_SESSION.reset(self._token)
            self._token = None

    @property
    def total_cost_usd(self) -> float:
        return sum(r.total_cost_usd for r in self.results)

    @property
    def total_baseline_cost_usd(self) -> float:
        return sum(r.baseline_cost_usd for r in self.results)

    @property
    def total_latency_ms(self) -> float:
        return sum(r.total_latency_ms for r in self.results)

    @property
    def total_escalations(self) -> int:
        return sum(r.escalations for r in self.results)

    @property
    def remaining_budget_usd(self) -> Optional[float]:
        if self.policy.budget_usd is None:
            return None
        return max(0.0, self.policy.budget_usd - self.total_cost_usd)

    def record(self, result: CascadeResult) -> None:
        self.results.append(result)

    def summary(self) -> Dict[str, Any]:
        baseline = self.total_baseline_cost_usd
        cost = self.total_cost_usd
        savings_pct = ((baseline - cost) / baseline * 100.0) if baseline > 0 else 0.0
        return {
            "runs": len(self.results),
            "total_cost_usd": round(cost, 6),
            "baseline_cost_usd": round(baseline, 6),
            "savings_usd": round(baseline - cost, 6),
            "savings_pct": round(savings_pct, 1),
            "total_latency_ms": round(self.total_latency_ms, 1),
            "total_escalations": self.total_escalations,
            "remaining_budget_usd": (
                None if self.remaining_budget_usd is None else round(self.remaining_budget_usd, 6)
            ),
        }

    def trace(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for idx, r in enumerate(self.results, 1):
            out.append(
                {
                    "run": idx,
                    "domain": r.domain,
                    "complexity": r.complexity,
                    "final_model": r.final_model,
                    "cost_usd": round(r.total_cost_usd, 6),
                    "savings_pct": r.savings_pct,
                    "escalations": r.escalations,
                    "passed": r.passed_validation,
                    "attempts": [
                        {
                            "model": a.model_id,
                            "skipped": a.skipped,
                            "skip_reason": a.skip_reason,
                            "error": a.error,
                            "summary": a.validation.summary if a.validation else "",
                        }
                        for a in r.attempts
                    ],
                }
            )
        return out


def get_active_session() -> Optional[RunSession]:
    return _ACTIVE_SESSION.get()


def run(
    *,
    budget_usd: Optional[float] = None,
    max_latency_ms: Optional[float] = None,
    max_escalations: Optional[int] = None,
    allow_providers: Optional[List[str]] = None,
    local_only: bool = False,
) -> RunSession:
    """Create a scoped policy session (`with gateflow.run(budget_usd=0.05) as s:`)."""
    return RunSession(
        RunPolicy(
            budget_usd=budget_usd,
            max_latency_ms=max_latency_ms,
            max_escalations=max_escalations,
            allow_providers=allow_providers,
            local_only=local_only,
        )
    )
