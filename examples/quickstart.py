"""Minimal quickstart showing GateFlow's hard gates, adaptive routing, and budget harness."""

from gateflow import (
    GateFlowEngine,
    ToolSpec,
    build_default_providers,
    run,
)

engine = GateFlowEngine(providers=build_default_providers(seed=42))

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

with run(budget_usd=0.02) as session:
    r1 = engine.run_prompt("What is HTTP 429?")
    r2 = engine.run_prompt("Extract vendor, total, currency into JSON.", json_schema=invoice_schema)
    r3 = engine.run_prompt("Find our retry policy in docs.", tools=[search_tool])

for r in (r1, r2, r3):
    print(f"[{r.domain}] final={r.final_model} saved={r.savings_pct:.1f}% passed={r.passed_validation}")

print("Session summary:", session.summary())
