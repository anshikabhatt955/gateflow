"""Built-in multi-domain benchmark comparing flagship vs naive vs GateFlow adaptive."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .engine import GateFlowEngine
from .providers import SimulatedProvider
from .registry import ModelRegistry
from .router import AdaptiveRouter
from .types import ToolSpec


@dataclass
class BenchTask:
    prompt: str
    json_schema: Optional[dict] = None
    tools: Optional[List[ToolSpec]] = None


def default_benchmark_tasks() -> List[BenchTask]:
    """36 realistic tasks balanced across all 6 domains (simple, json, math, code, tool_use, reasoning)."""
    user_schema = {
        "type": "object",
        "required": ["name", "email", "role"],
        "properties": {
            "name": {"type": "string"},
            "email": {"type": "string"},
            "role": {"type": "string", "enum": ["extracted_role", "admin", "member"]},
        },
    }
    invoice_schema = {
        "type": "object",
        "required": ["vendor", "total", "currency"],
        "properties": {
            "vendor": {"type": "string"},
            "total": {"type": "number"},
            "currency": {"type": "string"},
        },
    }
    search_tool = ToolSpec(
        name="search_docs",
        description="Search internal documentation.",
        required_args=["query", "limit"],
        arg_types={"query": "string", "limit": "int"},
    )
    sql_tool = ToolSpec(
        name="run_readonly_sql",
        description="Run a read-only SQL query.",
        required_args=["sql"],
        arg_types={"sql": "string"},
    )

    tasks: List[BenchTask] = [
        # Simple (6)
        BenchTask("What is the difference between TCP and UDP?"),
        BenchTask("Define idempotency in REST APIs in one paragraph."),
        BenchTask("What does HTTP 429 mean?"),
        BenchTask("Summarize the purpose of a git rebase."),
        BenchTask("What is a foreign key in a relational database?"),
        BenchTask("Name three benefits of using environment variables."),
        # JSON extraction (6)
        BenchTask("Extract name, email, and role into JSON: Priya Nair <priya@acme.io>", json_schema=user_schema),
        BenchTask("Return valid JSON schema with vendor, total, and currency for invoice #401.", json_schema=invoice_schema),
        BenchTask("Parse this profile into structured JSON output: Dev Rao, dev@lab.org.", json_schema=user_schema),
        BenchTask("Extract structured JSON fields from the cloud receipt PDF text.", json_schema=invoice_schema),
        BenchTask("Return only valid JSON for user onboarding record: Sara Chen.", json_schema=user_schema),
        BenchTask("Extract invoice vendor, total amount, and currency into JSON.", json_schema=invoice_schema),
        # Math (6)
        BenchTask("Solve the equation 3x + 7 = 28 and verify the answer."),
        BenchTask("Calculate the compound probability of drawing two aces without replacement."),
        BenchTask("Compute the derivative of x^3 * sin(x) using the product rule."),
        BenchTask("Find the variance of the dataset [4, 8, 6, 5, 3, 2, 8, 9]."),
        BenchTask("Solve the combinatorics problem: how many subsets of size 3 from 10 items?"),
        BenchTask("Compute the modular inverse of 7 modulo 26 step by step."),
        # Code (6)
        BenchTask("Write a Python function for binary search with edge case handling and time complexity."),
        BenchTask("Refactor this async Python api endpoint and validate input constraints."),
        BenchTask("Implement an LRU cache class in Python with O(1) get and put."),
        BenchTask("Write a Python regex validator for semantic version strings with edge cases."),
        BenchTask("Debug a deadlock in a Python asyncio producer-consumer queue."),
        BenchTask("Write a SQL query and Python unittest to verify duplicate row detection."),
        # Tool use (6)
        BenchTask("Find our rate-limiting policy in the docs.", tools=[search_tool]),
        BenchTask("Look up the top 5 active enterprise tenants.", tools=[sql_tool]),
        BenchTask("Search documentation for OAuth PKCE refresh tokens.", tools=[search_tool]),
        BenchTask("Query monthly revenue breakdown using read-only SQL.", tools=[sql_tool]),
        BenchTask("Search internal docs for incident rollback runbooks.", tools=[search_tool]),
        BenchTask("Count failed webhook deliveries from the last 24 hours.", tools=[sql_tool]),
        # Reasoning (6)
        BenchTask("Architect a multi-region rate limiter that must scale to 1000000 RPS with trade-offs and failure modes."),
        BenchTask("Compare and contrast Raft vs Paxos consensus trade-offs under network partitions and edge cases."),
        BenchTask("Perform a security audit and threat model for a multi-tenant AI agent sandbox handling GDPR compliance."),
        BenchTask("Diagnose root cause of cascading retries causing tail-latency spikes in a distributed queue."),
        BenchTask("Design a distributed billing ledger with idempotency constraints and strict auditability trade-offs."),
        BenchTask("Evaluate legal and compliance strategy for cross-border medical LLM inference with fallback policies."),
    ]
    return tasks


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _run_mode(
    tasks: List[BenchTask],
    mode_name: str,
    strategy: str,
    seed: int,
    local_only: bool = False,
    min_tier: int = 0,
) -> Dict[str, Any]:
    registry = ModelRegistry.load_default()
    if min_tier > 0:
        # Filter to only flagship models for the "always_flagship" baseline
        filtered = [m for m in registry.all_models() if m.tier >= min_tier]
        registry = ModelRegistry(filtered)

    sim = SimulatedProvider(seed=seed)
    providers = {"ollama": sim, "openai": sim, "anthropic": sim, "gemini": sim}
    router = AdaptiveRouter()
    engine = GateFlowEngine(registry=registry, providers=providers, router=router)

    costs: List[float] = []
    latencies: List[float] = []
    passed = 0
    hard_fails_final = 0
    skipped_drafts = 0
    escalations = 0
    total_attempts = 0
    model_counts: Dict[str, int] = {}

    for t in tasks:
        res = engine.run_prompt(
            t.prompt,
            json_schema=t.json_schema,
            tools=t.tools,
            strategy=strategy,  # type: ignore[arg-type]
            local_only=local_only,
        )
        costs.append(res.total_cost_usd)
        latencies.append(res.total_latency_ms)
        if res.passed_validation:
            passed += 1
        if res.validation and not res.validation.hard_passed:
            hard_fails_final += 1
        escalations += res.escalations
        skipped_drafts += sum(1 for a in res.attempts if a.skipped)
        total_attempts += sum(1 for a in res.attempts if not a.skipped)
        model_counts[res.final_model] = model_counts.get(res.final_model, 0) + 1

    return {
        "mode": mode_name,
        "strategy": strategy,
        "tasks": len(tasks),
        "total_cost_usd": round(sum(costs), 6),
        "avg_cost_usd": round(statistics.mean(costs), 6),
        "p50_latency_ms": round(_percentile(latencies, 50), 1),
        "p95_latency_ms": round(_percentile(latencies, 95), 1),
        "avg_latency_ms": round(statistics.mean(latencies), 1),
        "pass_rate_pct": round(passed / len(tasks) * 100.0, 1),
        "hard_gate_fail_final": hard_fails_final,
        "escalations": escalations,
        "skipped_drafts": skipped_drafts,
        "total_model_calls": total_attempts,
        "model_counts": model_counts,
        "router_stats": router.snapshot(),
    }


def run_benchmark(seed: int = 42) -> Dict[str, Any]:
    """Compare Always-Flagship, Classic Speculative Cascade, and GateFlow Adaptive."""
    tasks = default_benchmark_tasks()
    # Run 2 passes (72 total requests) so the adaptive router learns in pass 1 and shines in pass 2.
    workload = tasks + tasks

    flagship = _run_mode(workload, "Always Flagship", strategy="direct", seed=seed, min_tier=2)
    classic = _run_mode(workload, "Classic Cascade (speculative)", strategy="speculative", seed=seed)
    adaptive = _run_mode(workload, "GateFlow Adaptive", strategy="adaptive", seed=seed)

    base_cost = flagship["total_cost_usd"]
    for row in (flagship, classic, adaptive):
        row["savings_vs_flagship_pct"] = (
            round((base_cost - row["total_cost_usd"]) / base_cost * 100.0, 1)
            if base_cost > 0
            else 0.0
        )

    return {
        "seed": seed,
        "workload_size": len(workload),
        "results": [flagship, classic, adaptive],
    }
