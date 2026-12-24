"""Unit and integration tests for GateFlow."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gateflow import (
    AdaptiveRouter,
    GateFlowEngine,
    GenerationRequest,
    GenerationResponse,
    ModelRegistry,
    ModelSpec,
    ProviderError,
    SimulatedProvider,
    ToolCall,
    ToolSpec,
    TwoStageValidator,
    classify_request,
    median_confidence,
    run,
    run_benchmark,
)
from gateflow.providers import BaseProvider


class FailingProvider(BaseProvider):
    def __init__(self, fail_times: int = 10) -> None:
        self.calls = 0
        self.fail_times = fail_times

    def generate(self, spec, request, sanitized_params):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ProviderError(f"boom from {spec.id}")
        return GenerationResponse(
            model_id=spec.id,
            provider=spec.provider,
            text="Recovered cleanly after transient error with full explanation.",
            input_tokens=20,
            output_tokens=20,
            latency_ms=50.0,
            cost_usd=spec.estimate_cost(20, 20),
        )


class RegistryTests(unittest.TestCase):
    def test_longest_prefix_pricing_match(self) -> None:
        reg = ModelRegistry.load_default()
        # Must match 'gpt-5-mini' (len 10), NOT 'gpt-5' (len 5)
        spec = reg.get("gpt-5-mini-2026-03-01")
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertEqual(spec.id, "gpt-5-mini")

        cost, matched = reg.estimate_cost("gpt-5-mini-2026-03-01", 1_000_000, 0)
        self.assertEqual(matched, "gpt-5-mini")
        self.assertAlmostEqual(cost, 0.25, places=6)

    def test_deprecated_models_excluded_by_default(self) -> None:
        reg = ModelRegistry.load_default()
        active_ids = {m.id for m in reg.all_models(include_deprecated=False)}
        all_ids = {m.id for m in reg.all_models(include_deprecated=True)}
        self.assertIn("gpt-4o", all_ids)
        self.assertNotIn("gpt-4o", active_ids)
        self.assertNotIn("claude-3-5-haiku-20241022", active_ids)

    def test_sanitize_params_strips_unsupported_temperature(self) -> None:
        reg = ModelRegistry.load_default()
        gpt5 = reg.get("gpt-5")
        assert gpt5 is not None
        req = GenerationRequest(prompt="hi", temperature=0.7, max_tokens=999999)
        params = reg.sanitize_params(gpt5, req)
        self.assertNotIn("temperature", params)
        self.assertEqual(params["max_tokens"], gpt5.max_output_tokens)

        gemini_pro = reg.get("gemini-2.5-pro")
        assert gemini_pro is not None
        params_g = reg.sanitize_params(gemini_pro, req)
        self.assertEqual(params_g["temperature"], 0.7)


class ValidatorTests(unittest.TestCase):
    def test_median_confidence_even_and_odd(self) -> None:
        # Even count: probabilities [exp(-1.0), exp(-0.5), exp(-0.2), exp(0.0)]
        lps = [0.0, -1.0, -0.2, -0.5]
        expected = (math.exp(-0.5) + math.exp(-0.2)) / 2.0
        self.assertAlmostEqual(median_confidence(lps), expected, places=6)

        # Odd count: middle of [exp(-1.0), exp(-0.3), exp(-0.1)]
        self.assertAlmostEqual(median_confidence([-1.0, -0.1, -0.3]), math.exp(-0.3), places=6)
        self.assertEqual(median_confidence([]), 0.0)

    def test_invalid_json_cannot_be_averaged_away(self) -> None:
        validator = TwoStageValidator(soft_threshold=0.50)
        req = GenerationRequest(
            prompt="Extract vendor and total into JSON.",
            json_schema={"type": "object", "required": ["vendor", "total"]},
        )
        resp = GenerationResponse(
            model_id="cheap",
            provider="ollama",
            text='{"vendor": "Acme", "total": 99',  # broken JSON syntax!
            input_tokens=20,
            output_tokens=20,
            latency_ms=100,
            cost_usd=0.0,
            metadata={"confidence": 0.99},  # very high soft signal!
        )
        report = validator.validate(req, resp)
        self.assertFalse(report.hard_passed)
        self.assertFalse(report.passed)
        self.assertIn("json_valid", report.failed_hard_gates)
        self.assertGreater(report.soft_score, report.soft_threshold)

    def test_json_schema_rejects_bool_for_integer(self) -> None:
        validator = TwoStageValidator()
        req = GenerationRequest(
            prompt="Return count.",
            json_schema={"type": "object", "required": ["count"], "properties": {"count": {"type": "integer"}}},
        )
        resp = GenerationResponse(
            model_id="m",
            provider="openai",
            text='{"count": true}',
            input_tokens=10,
            output_tokens=10,
            latency_ms=50,
            cost_usd=0.0,
        )
        report = validator.validate(req, resp)
        self.assertFalse(report.hard_passed)
        self.assertIn("json_schema", report.failed_hard_gates)

    def test_hallucinated_tool_fails_hard_gate(self) -> None:
        validator = TwoStageValidator(soft_threshold=0.40)
        tool = ToolSpec(name="search_docs", required_args=["query"], arg_types={"query": "string"})
        req = GenerationRequest(prompt="Search docs for auth.", tools=[tool])
        resp = GenerationResponse(
            model_id="cheap",
            provider="ollama",
            text="Searching internal documentation for auth policies right away.",
            input_tokens=15,
            output_tokens=15,
            latency_ms=80,
            cost_usd=0.0,
            tool_calls=[ToolCall(name="delete_database", arguments={})],
            metadata={"confidence": 0.99},
        )
        report = validator.validate(req, resp)
        self.assertFalse(report.hard_passed)
        self.assertFalse(report.passed)
        self.assertIn("tool_call_exists", report.failed_hard_gates)

    def test_python_syntax_error_fails_hard_gate(self) -> None:
        validator = TwoStageValidator()
        req = GenerationRequest(prompt="Write a python add function.")
        resp = GenerationResponse(
            model_id="cheap",
            provider="ollama",
            text="```python\ndef add(a, b)\n    return a + b\n```",
            input_tokens=10,
            output_tokens=20,
            latency_ms=80,
            cost_usd=0.0,
        )
        report = validator.validate(req, resp)
        self.assertFalse(report.hard_passed)
        self.assertIn("python_syntax", report.failed_hard_gates)


class RouterAndEngineTests(unittest.TestCase):
    def test_classifier_prioritizes_explicit_contracts(self) -> None:
        tool = ToolSpec(name="lookup", required_args=["id"])
        dom, _ = classify_request(GenerationRequest(prompt="Write a python script", tools=[tool]))
        self.assertEqual(dom, "tool_use")

        dom2, _ = classify_request(
            GenerationRequest(prompt="Hello", json_schema={"type": "object"})
        )
        self.assertEqual(dom2, "json")

        dom3, _ = classify_request(
            GenerationRequest(prompt="Write a Python function for binary search with edge case handling.")
        )
        self.assertEqual(dom3, "code")

    def test_adaptive_router_skips_hopeless_draft_and_persists(self) -> None:
        spec_t0 = ModelSpec("tiny", "ollama", 0, 0.0, 0.0)
        router = AdaptiveRouter(min_trials_to_skip=3, skip_pass_threshold=0.40)

        for _ in range(5):
            router.record("reasoning", "tiny", passed=False, latency_ms=200, cost_usd=0.0)

        skip, reason = router.should_skip(spec_t0, "reasoning", 0.5, "adaptive", is_last=False)
        self.assertTrue(skip)
        self.assertIn("adaptive skip", reason)

        # Last tier is never skipped
        skip_last, _ = router.should_skip(spec_t0, "reasoning", 0.99, "adaptive", is_last=True)
        self.assertFalse(skip_last)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "stats.json"
            router.save(p)
            loaded = AdaptiveRouter(stats_path=p)
            self.assertEqual(loaded.get_stats("reasoning", "tiny").failures, 5)

    def test_session_budget_stops_escalation(self) -> None:
        reg = ModelRegistry.load_default()
        # Force tier 0 to fail hard gate, verify budget=0.0 stops escalation to paid tiers
        engine = GateFlowEngine(
            registry=reg,
            providers={"ollama": FailingProvider(fail_times=0)},
        )
        req_schema = {"type": "object", "required": ["must_exist"]}

        class AlwaysBadJson(BaseProvider):
            def generate(self, spec, request, sanitized_params):
                return GenerationResponse(
                    model_id=spec.id,
                    provider=spec.provider,
                    text="not json at all",
                    input_tokens=100,
                    output_tokens=100,
                    latency_ms=100,
                    cost_usd=0.005,  # exceeds budget cap!
                )

        engine.providers = {
            "ollama": AlwaysBadJson(),
            "openai": AlwaysBadJson(),
            "anthropic": AlwaysBadJson(),
            "gemini": AlwaysBadJson(),
        }
        with run(budget_usd=0.001) as s:
            res = engine.run_prompt("Extract fields.", json_schema=req_schema)
        self.assertTrue(res.budget_exceeded)
        self.assertEqual(res.escalations, 0)
        self.assertEqual(s.summary()["runs"], 1)

    def test_provider_error_escalates_and_opens_circuit_breaker(self) -> None:
        failing = FailingProvider(fail_times=100)
        good_sim = SimulatedProvider(seed=7)
        engine = GateFlowEngine(
            registry=ModelRegistry.load_default(),
            providers={
                "ollama": failing,
                "gemini": good_sim,
                "openai": good_sim,
                "anthropic": good_sim,
            },
            max_retries_per_model=0,
            failure_threshold=2,
        )
        # First 2 calls hit ollama and fail, opening the circuit breaker
        r1 = engine.run_prompt("What is TCP?")
        r2 = engine.run_prompt("What is UDP?")
        self.assertTrue(r1.passed_validation)
        self.assertTrue(r2.passed_validation)
        calls_before = failing.calls

        # 3rd call skips ollama via circuit breaker
        r3 = engine.run_prompt("What is HTTP?")
        self.assertTrue(r3.passed_validation)
        self.assertEqual(failing.calls, calls_before)
        self.assertTrue(any("circuit breaker" in a.skip_reason for a in r3.attempts))

    def test_benchmark_runs_and_saves_money(self) -> None:
        report = run_benchmark(seed=42)
        self.assertEqual(report["workload_size"], 72)
        flagship, classic, adaptive = report["results"]
        self.assertLess(adaptive["total_cost_usd"], flagship["total_cost_usd"])
        self.assertGreater(adaptive["savings_vs_flagship_pct"], 25.0)
        self.assertGreater(adaptive["skipped_drafts"], classic["skipped_drafts"])


if __name__ == "__main__":
    unittest.main()
