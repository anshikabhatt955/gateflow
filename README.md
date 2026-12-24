# GateFlow

**Hard-gated, adaptive model-cascading runtime for AI agents** — zero mandatory dependencies, built-in offline simulator, benchmark suite, and live local web dashboard.

Inspired by [`lemony-ai/cascadeflow`](https://github.com/lemony-ai/cascadeflow), **GateFlow** re-architects model cascading from scratch to fix real-world failure modes in naive weighted-score validators, hardcoded model presets, and pure speculative latency penalties.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/Dependencies-Zero-34d399)
![License](https://img.shields.io/badge/License-MIT-blue)
![Tests](https://img.shields.io/badge/Tests-13%20passing-34d399)

---

## Why GateFlow Is Better

| Problem in Naive Cascading | GateFlow's Fix |
| --- | --- |
| Weighted-average scoring can let **invalid JSON or hallucinated tool calls pass** when soft scores are high | **Two-stage validation**: strict binary **hard gates** (`json_valid`, `json_schema`, `tool_call_exists`, `tool_call_args`, `python_syntax` via `ast.parse`, `not_truncated`, `no_refusal_or_stub`) must ALL pass before soft scores are even counted |
| Hardcoded / retired model IDs & `temperature=0.7` causing HTTP 400 errors | **Data-driven `models.json` registry** with deprecation flags, `sunset_date`, and `sanitize_params()` that strips unsupported `temperature` |
| First-match prefix pricing errors (`gpt-5-mini-2026-03-01` → `gpt-5`) | **Longest-prefix lookup** in `ModelRegistry.get()` |
| Off-by-one median logprob confidence on even token counts | Exact even/odd `median_confidence()` |
| Pure speculative cascading pays double latency on domains where cheap models keep failing | **Online `AdaptiveRouter`** learns Beta-smoothed per-`(domain, model)` pass rates and skips hopeless drafts automatically |
| Hard to learn or demo without wiring multiple paid API keys | **Zero-key `SimulatedProvider`**, CLI demo/benchmark, and **GateFlow Studio** web dashboard out of the box |

---

## Architecture

```mermaid
flowchart TD
    A[Prompt + optional JSON Schema / Tools / Budget] --> B[Classifier <1ms<br/>simple / json / math / code / tool_use / reasoning]
    B --> C[Data-Driven Model Registry<br/>filters deprecated, policy, capabilities]
    C --> D[Adaptive Router + Circuit Breaker<br/>skips hopeless drafts from learned pass rates]
    D --> E[Execute Tier N<br/>sanitize_params strips unsupported temp]
    E --> F{Stage 1: Hard Gates<br/>JSON / Schema / Tools / AST / Refusal}
    F -- FAIL --> H{Budget & Tier left?}
    F -- PASS --> G{Stage 2: Soft Scorers<br/>length / alignment / repetition / logprobs}
    G -- FAIL --> H
    G -- PASS --> I[Return Answer + Cost Trace + Update Beliefs]
    H -- YES --> D
    H -- NO --> I
```

Read the full learning guide in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Benchmark Results (Zero-Key Simulator, 72 Tasks, `seed=42`)

Reproduce with `python -m gateflow bench --seed 42` (2 passes across 6 domains: `simple`, `json`, `math`, `code`, `tool_use`, `reasoning`):

| Mode | Total Cost ($) | Savings | p50 Latency | p95 Latency | Pass Rate | Drafts Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Always Flagship** | `$0.11021` | `0.0%` | `1176.6 ms` | `1509.1 ms` | `93.1%` | `0` |
| **Classic Cascade (speculative)** | `$0.01534` | `86.1%` | `465.7 ms` | `1662.2 ms` | `98.6%` | `0` |
| **GateFlow Adaptive** | `$0.01660` | **`84.9%`** | **`442.6 ms`** | **`1635.2 ms`** | **`100.0%`** | **`18`** |

> GateFlow Adaptive cuts cost by **84.9%** vs Always Flagship, runs **2.66× faster at p50**, beats Classic Cascade on both **p50 and p95 latency**, and achieves a **100.0% validation pass rate** by skipping 18 hopeless drafts.

*(Note: benchmarks use the deterministic built-in `SimulatedProvider` so anyone can reproduce them without API keys. Connect live OpenAI-compatible or Ollama endpoints via env vars below.)*

---

## Quick Start

```bash
git clone https://github.com/<your-username>/gateflow.git
cd gateflow
pip install -e .

# 1. Watch hard-gated cascading + cost savings in your terminal
gateflow demo

# 2. Run the 72-task benchmark comparison
gateflow bench

# 3. Verify longest-prefix registry lookup & deprecation status
gateflow registry --lookup gpt-5-mini-2026-03-01

# 4. Launch the interactive local web dashboard
gateflow serve
```

### Python API

```python
from gateflow import GateFlowEngine, ToolSpec, build_default_providers, run

engine = GateFlowEngine(providers=build_default_providers(seed=42))

schema = {
    "type": "object",
    "required": ["vendor", "total", "currency"],
    "properties": {
        "vendor": {"type": "string"},
        "total": {"type": "number"},
        "currency": {"type": "string"},
    },
}

with run(budget_usd=0.02) as session:
    res = engine.run_prompt(
        "Extract vendor, total, and currency into JSON.",
        json_schema=schema,
    )

print(res.final_model, res.savings_pct, res.validation.summary)
print(session.summary())
```

### Connecting Real Models (Optional)

GateFlow uses stdlib `urllib` — no extra SDK installs required:

```bash
# OpenAI (or any OpenAI-compatible API: Groq, Together, vLLM)
export OPENAI_API_KEY="sk-..."
export OPENAI_BASE_URL="https://api.openai.com/v1"

# Local Ollama
export OLLAMA_BASE_URL="http://127.0.0.1:11434/v1"
```

When env vars are unset, GateFlow falls back cleanly to `SimulatedProvider`.

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

GitHub Actions CI runs the unit tests and benchmark smoke test across Python 3.10, 3.11, and 3.12 on every push.

---

## Project Layout

```text
gateflow/
├── src/gateflow/
│   ├── data/models.json   # Data-driven model pricing, capabilities, deprecations
│   ├── web/index.html     # Zero-build GateFlow Studio visual dashboard
│   ├── registry.py        # Longest-prefix matching & parameter sanitization
│   ├── classifier.py      # <1ms domain & complexity classifier
│   ├── validators.py      # Two-stage Hard Gates + Soft Scorers
│   ├── router.py          # Online Beta-smoothed adaptive router
│   ├── harness.py         # Budget/latency/policy session harness
│   ├── providers.py       # OpenAI-compatible/Ollama adapter + SimulatedProvider
│   ├── engine.py          # Core cascading runtime + circuit breaker
│   ├── benchmarks.py      # 72-task multi-domain benchmark suite
│   ├── server.py          # Local HTTP server for Studio dashboard
│   └── cli.py             # demo | bench | registry | serve
├── docs/ARCHITECTURE.md   # Deep-dive learning guide vs cascadeflow
├── examples/quickstart.py # Minimal runnable script
├── tests/test_gateflow.py # 13 unit & integration tests
└── .github/workflows/ci.yml
```

## License

MIT © 2026 Anshika
