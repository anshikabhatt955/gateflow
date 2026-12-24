"""GateFlowEngine: hard-gated, adaptive, budget-aware model-cascading runtime."""

from __future__ import annotations

import time
from typing import Dict, List, Optional

from .classifier import classify_request
from .harness import get_active_session
from .providers import BaseProvider, ProviderError, SimulatedProvider
from .registry import ModelRegistry
from .router import AdaptiveRouter
from .types import (
    AttemptRecord,
    CascadeResult,
    GenerationRequest,
    GenerationResponse,
    ModelSpec,
    Strategy,
    ToolSpec,
)
from .validators import TwoStageValidator


class GateFlowEngine:
    """Orchestrates classification, adaptive routing, execution, and hard-gated validation."""

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        providers: Optional[Dict[str, BaseProvider]] = None,
        router: Optional[AdaptiveRouter] = None,
        validator: Optional[TwoStageValidator] = None,
        default_strategy: Strategy = "adaptive",
        max_retries_per_model: int = 1,
        failure_threshold: int = 3,
    ) -> None:
        self.registry = registry or ModelRegistry.load_default()
        self._fallback_sim = SimulatedProvider(seed=42)
        self.providers = providers or {}
        self.router = router or AdaptiveRouter()
        self.validator = validator or TwoStageValidator()
        self.default_strategy: Strategy = default_strategy
        self.max_retries_per_model = max_retries_per_model
        self.failure_threshold = failure_threshold
        self._consecutive_failures: Dict[str, int] = {}

    def _provider_for(self, spec: ModelSpec) -> BaseProvider:
        return self.providers.get(spec.provider, self._fallback_sim)

    def _is_circuit_open(self, model_id: str) -> bool:
        return self._consecutive_failures.get(model_id, 0) >= self.failure_threshold

    def run_prompt(
        self,
        prompt: str,
        *,
        system: str = "",
        temperature: Optional[float] = 0.2,
        max_tokens: int = 1024,
        json_schema: Optional[dict] = None,
        tools: Optional[List[ToolSpec]] = None,
        strategy: Optional[Strategy] = None,
        allow_providers: Optional[List[str]] = None,
        local_only: bool = False,
        budget_usd: Optional[float] = None,
        max_escalations: Optional[int] = None,
        learn: bool = True,
        metadata: Optional[dict] = None,
    ) -> CascadeResult:
        """Execute a prompt through the hard-gated cascading runtime."""
        session = get_active_session()
        eff_strategy: Strategy = strategy or self.default_strategy
        eff_providers = allow_providers or (
            session.policy.allow_providers if session else None
        )
        eff_local = local_only or (session.policy.local_only if session else False)
        eff_budget = budget_usd
        if eff_budget is None and session is not None:
            eff_budget = session.remaining_budget_usd
        eff_max_esc = max_escalations
        if eff_max_esc is None and session is not None:
            eff_max_esc = session.policy.max_escalations

        request = GenerationRequest(
            prompt=prompt,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            json_schema=json_schema,
            tools=list(tools or []),
            metadata=dict(metadata or {}),
        )
        domain, complexity = classify_request(request)
        request.metadata.setdefault("domain", domain)
        request.metadata.setdefault("complexity", complexity)

        chain = self.registry.select_chain(
            allow_providers=eff_providers,
            local_only=eff_local,
            require_tools=bool(request.tools),
            require_json_mode=request.json_schema is not None,
        )
        if not chain:
            # Relax json_mode requirement if no provider advertises native JSON mode
            chain = self.registry.select_chain(
                allow_providers=eff_providers,
                local_only=eff_local,
                require_tools=bool(request.tools),
            )
        if not chain:
            raise RuntimeError("No eligible healthy models found in registry for policy.")

        flagship = chain[-1]
        plan = self.router.plan_chain(chain, domain, complexity, eff_strategy)

        attempts: List[AttemptRecord] = []
        total_cost = 0.0
        total_latency = 0.0
        total_in = 0
        total_out = 0
        escalations = 0
        last_response: Optional[GenerationResponse] = None
        last_report = None
        last_spec: ModelSpec = flagship
        policy_note = ""
        budget_exceeded = False
        executed_count = 0

        for idx, (spec, skip, skip_reason) in enumerate(plan, 1):
            is_last = idx == len(plan)

            if skip:
                attempts.append(
                    AttemptRecord(
                        step=idx,
                        model_id=spec.id,
                        provider=spec.provider,
                        tier=spec.tier,
                        latency_ms=0.0,
                        cost_usd=0.0,
                        input_tokens=0,
                        output_tokens=0,
                        skipped=True,
                        skip_reason=skip_reason,
                    )
                )
                continue

            if self._is_circuit_open(spec.id) and not is_last:
                attempts.append(
                    AttemptRecord(
                        step=idx,
                        model_id=spec.id,
                        provider=spec.provider,
                        tier=spec.tier,
                        latency_ms=0.0,
                        cost_usd=0.0,
                        input_tokens=0,
                        output_tokens=0,
                        skipped=True,
                        skip_reason="circuit breaker open after consecutive errors",
                    )
                )
                continue

            # Enforce budget cap before escalating beyond the first attempt
            if executed_count > 0 and eff_budget is not None and total_cost >= eff_budget:
                budget_exceeded = True
                policy_note = f"stopped escalation: budget cap ${eff_budget:.4f} reached"
                break

            if executed_count > 0 and eff_max_esc is not None and escalations >= eff_max_esc:
                policy_note = f"stopped escalation: max_escalations={eff_max_esc} reached"
                break

            sanitized = self.registry.sanitize_params(spec, request)
            provider = self._provider_for(spec)

            resp: Optional[GenerationResponse] = None
            last_err: Optional[str] = None
            for retry in range(self.max_retries_per_model + 1):
                try:
                    resp = provider.generate(spec, request, sanitized)
                    self._consecutive_failures[spec.id] = 0
                    break
                except ProviderError as exc:
                    last_err = str(exc)
                    self._consecutive_failures[spec.id] = (
                        self._consecutive_failures.get(spec.id, 0) + 1
                    )
                    if retry < self.max_retries_per_model:
                        time.sleep(0.02 * (retry + 1))

            if resp is None:
                attempts.append(
                    AttemptRecord(
                        step=idx,
                        model_id=spec.id,
                        provider=spec.provider,
                        tier=spec.tier,
                        latency_ms=0.0,
                        cost_usd=0.0,
                        input_tokens=0,
                        output_tokens=0,
                        error=last_err or "provider failure",
                    )
                )
                if executed_count > 0:
                    escalations += 1
                continue

            if executed_count > 0:
                escalations += 1
            executed_count += 1

            report = self.validator.validate(request, resp)
            total_cost += resp.cost_usd
            total_latency += resp.latency_ms
            total_in += resp.input_tokens
            total_out += resp.output_tokens
            last_response = resp
            last_report = report
            last_spec = spec

            attempts.append(
                AttemptRecord(
                    step=idx,
                    model_id=spec.id,
                    provider=spec.provider,
                    tier=spec.tier,
                    latency_ms=resp.latency_ms,
                    cost_usd=resp.cost_usd,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    validation=report,
                    text_preview=(resp.text or "")[:160],
                )
            )

            if learn:
                self.router.record(
                    domain=domain,
                    model_id=spec.id,
                    passed=report.passed,
                    latency_ms=resp.latency_ms,
                    cost_usd=resp.cost_usd,
                )

            if report.passed:
                break

        # Baseline = cost if we had sent the exact same final token load straight to flagship
        ref_in = last_response.input_tokens if last_response else 50
        ref_out = last_response.output_tokens if last_response else 120
        baseline_cost = flagship.estimate_cost(ref_in, ref_out)
        # Ensure sensible baseline for comparisons when cheap output is shorter than flagship
        if last_spec.id != flagship.id:
            baseline_cost = max(baseline_cost, flagship.estimate_cost(ref_in, max(ref_out, 140)))
        savings_usd = baseline_cost - total_cost
        savings_pct = (savings_usd / baseline_cost * 100.0) if baseline_cost > 0 else 0.0

        result = CascadeResult(
            prompt=prompt,
            domain=domain,
            complexity=complexity,
            strategy=eff_strategy,
            final_model=last_spec.id,
            final_provider=last_spec.provider,
            final_tier=last_spec.tier,
            text=last_response.text if last_response else "",
            tool_calls=list(last_response.tool_calls) if last_response else [],
            total_cost_usd=round(total_cost, 6),
            total_latency_ms=round(total_latency, 1),
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            escalations=escalations,
            baseline_cost_usd=round(baseline_cost, 6),
            savings_usd=round(savings_usd, 6),
            savings_pct=round(savings_pct, 1),
            passed_validation=bool(last_report and last_report.passed),
            validation=last_report,
            attempts=attempts,
            policy_note=policy_note,
            budget_exceeded=budget_exceeded,
        )
        if session is not None:
            session.record(result)
        return result
