"""Command-line interface for GateFlow (`gateflow demo|bench|registry|serve`)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .benchmarks import run_benchmark
from .engine import GateFlowEngine
from .harness import run
from .providers import build_default_providers
from .registry import ModelRegistry
from .router import AdaptiveRouter
from .server import serve
from .types import ToolSpec


def _cmd_demo(args: argparse.Namespace) -> int:
    registry = ModelRegistry.load_default()
    engine = GateFlowEngine(
        registry=registry,
        providers=build_default_providers(seed=args.seed),
        router=AdaptiveRouter(),
    )

    schema = {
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

    samples = [
        ("What is the difference between TCP and UDP?", None, None),
        ("Extract vendor, total, and currency into valid JSON schema.", schema, None),
        ("Search our docs for OAuth refresh token rotation policy.", None, [search_tool]),
        ("Write a Python function for binary search with edge case handling.", None, None),
        ("Architect a multi-region distributed rate limiter with trade-offs and threat model.", None, None),
    ]

    print("GateFlow Demo — Hard-Gated Adaptive Model Cascading")
    print("=" * 68)
    with run(budget_usd=0.05) as session:
        for i, (prompt, js, tools) in enumerate(samples, 1):
            res = engine.run_prompt(prompt, json_schema=js, tools=tools)
            print(f"\n[{i}] ({res.domain}, complexity={res.complexity})")
            print(f"    Prompt : {prompt}")
            for a in res.attempts:
                if a.skipped:
                    print(f"    Step {a.step}: {a.model_id:<20} SKIPPED  ({a.skip_reason})")
                else:
                    status = "PASS" if (a.validation and a.validation.passed) else "FAIL"
                    detail = a.validation.summary if a.validation else (a.error or "")
                    print(
                        f"    Step {a.step}: {a.model_id:<20} {status:<8} "
                        f"{a.latency_ms:6.0f}ms  ${a.cost_usd:.5f}  | {detail}"
                    )
            print(
                f"    => Final: {res.final_model} | "
                f"Cost: ${res.total_cost_usd:.5f} (saved {res.savings_pct:.1f}% vs flagship)"
            )

    summary = session.summary()
    print("\n" + "=" * 68)
    print(
        f"Session Summary: {summary['runs']} runs | "
        f"Total=${summary['total_cost_usd']:.5f} vs Baseline=${summary['baseline_cost_usd']:.5f} | "
        f"Saved {summary['savings_pct']:.1f}% | Escalations={summary['total_escalations']}"
    )
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    report = run_benchmark(seed=args.seed)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(
        f"GateFlow Benchmark — {report['workload_size']} multi-domain tasks "
        f"(seed={report['seed']})"
    )
    print("-" * 88)
    print(
        f"{'Mode':<31} {'Cost ($)':>10} {'Saved':>8} {'p50 ms':>8} "
        f"{'p95 ms':>8} {'Pass%':>7} {'Skipped':>8}"
    )
    print("-" * 88)
    for r in report["results"]:
        print(
            f"{r['mode']:<31} "
            f"{r['total_cost_usd']:>10.5f} "
            f"{r['savings_vs_flagship_pct']:>7.1f}% "
            f"{r['p50_latency_ms']:>8.1f} "
            f"{r['p95_latency_ms']:>8.1f} "
            f"{r['pass_rate_pct']:>6.1f}% "
            f"{r['skipped_drafts']:>8}"
        )
    print("-" * 88)
    return 0


def _cmd_registry(args: argparse.Namespace) -> int:
    reg = ModelRegistry.load_default()
    if args.lookup:
        spec = reg.get(args.lookup)
        if spec is None:
            print(f"No matching model found for '{args.lookup}'")
            return 1
        print(
            f"'{args.lookup}' -> matched '{spec.id}' "
            f"(provider={spec.provider}, tier={spec.tier}, "
            f"in=${spec.input_cost_per_1m}/1M, out=${spec.output_cost_per_1m}/1M, "
            f"supports_temperature={spec.supports_temperature}, deprecated={spec.deprecated})"
        )
        return 0

    print(f"{'Model ID':<28} {'Prov':<10} {'T':<2} {'Out$/1M':>8} {'Temp?':>6} {'Status':>12}")
    print("-" * 74)
    for m in reg.all_models(include_deprecated=True):
        status = f"depr({m.sunset_date})" if m.deprecated else "active"
        print(
            f"{m.id:<28} {m.provider:<10} {m.tier:<2} "
            f"{m.output_cost_per_1m:>8.2f} "
            f"{('yes' if m.supports_temperature else 'no'):>6} "
            f"{status:>12}"
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    serve(host=args.host, port=args.port, open_browser=not args.no_open)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gateflow",
        description="Hard-gated, adaptive model-cascading runtime for AI agents.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run a zero-key interactive CLI walkthrough.")
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.set_defaults(func=_cmd_demo)

    p_bench = sub.add_parser("bench", help="Benchmark Flagship vs Classic Cascade vs Adaptive.")
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--json", action="store_true", help="Output JSON report.")
    p_bench.set_defaults(func=_cmd_bench)

    p_reg = sub.add_parser("registry", help="Inspect model registry & longest-prefix lookup.")
    p_reg.add_argument("--lookup", type=str, default="", help="Test longest-prefix matching for an ID.")
    p_reg.set_defaults(func=_cmd_registry)

    p_serve = sub.add_parser("serve", help="Launch GateFlow Studio visual dashboard.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--no-open", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
