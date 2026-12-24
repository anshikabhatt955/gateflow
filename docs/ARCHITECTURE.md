# GateFlow Architecture & Learning Guide

This guide explains **what model cascading is**, how `lemony-ai/cascadeflow` works, the **real-world weaknesses** we identified from its design and open issues, and how **GateFlow** fixes each one cleanly.

## 1. What is Model Cascading?

Most AI agent pipelines send *every* call—simple FAQ questions, JSON extraction, formatting, AND hard architecture design—to a single expensive flagship model.

A **static router** tries to guess *before* calling a model which tier to use. If it guesses too low, the user gets a broken answer.

A **cascading runtime** takes a smarter approach:
1. Classify the request domain and complexity.
2. Try a cheap/fast model first (speculative execution).
3. Validate the output immediately.
4. Return the cheap output if it passes—or **escalate** to a stronger model if it fails.

## 2. Weaknesses Found in `lemony-ai/cascadeflow` & How GateFlow Solves Them

| Issue in CascadeFlow | Why It Matters | GateFlow's Solution |
| --- | --- | --- |
| **Weighted-score gating (#199, #215)** | A broken JSON schema or hallucinated tool name can *pass* when soft heuristics score high. | **`TwoStageValidator`**: Hard gates (JSON, schema, tool existence, required args, arg types, Python `ast.parse`, refusal, truncation) must ALL pass before soft scores are even considered. |
| **Hardcoded retired model IDs & `temperature=0.7` (#209, #211, #217)** | Models get retired or reject `temperature` with HTTP 400. | **`ModelRegistry` (`models.json`)**: Data-driven capabilities (`supports_temperature`, `deprecated`, `sunset_date`) and automatic `sanitize_params()`. |
| **First-match prefix pricing (#198)** | `gpt-5-mini-2026-01` can wrongly match `gpt-5` pricing. | **Longest-prefix lookup** in `ModelRegistry.get()`. |
| **Even-length median logprob bug (#214)** | Skewed streaming confidence scores on even token counts. | **`median_confidence()`** computes exact average of the two middle probabilities. |
| **Worst-case escalation latency** | Pure cascading always pays draft latency even when a weak model fails 80% of the time on a domain. | **`AdaptiveRouter`**: Beta-smoothed per-`(domain, model)` pass rates learn online and skip hopeless drafts automatically. |
| **Hard to learn without paid keys** | New users can't see cascading work without wiring multiple API keys. | **Zero-key `SimulatedProvider` + `gateflow demo` + `gateflow serve`** visual dashboard out of the box. |

## 3. Request Flow Inside GateFlow

```text
prompt (+ optional json_schema, tools, budget_usd)
  │
  ▼
classifier.classify_request()        # <1ms regex + contract priority
  │
  ▼
registry.select_chain()              # filters deprecated, policy, tools/json caps
  │
  ▼
router.plan_chain()                  # adaptive skip + circuit breaker check
  │
  ▼
for each eligible model tier (Tier 0 → Tier 1 → Tier 2):
  ├─ registry.sanitize_params()      # drops unsupported temperature, caps tokens
  ├─ provider.generate()             # HTTP adapter or zero-key simulator
  ├─ TwoStageValidator.validate()    # Stage 1: Hard Gates │ Stage 2: Soft Scorers
  ├─ router.record()                 # update Beta-smoothed (domain, model) belief
  └─ PASS? → break & return trace    # FAIL? → check budget cap → escalate
```

## 4. Real-World Extensions You Can Build Next

If you want to keep expanding this repo for your GitHub portfolio:
- Add **streaming early-exit** (abort a rambling or invalid-JSON stream before it finishes generating).
- Add native **Anthropic Messages API** and **Gemini GenerateContent API** adapters alongside `OpenAICompatibleProvider`.
- Add **contextual embeddings** or a lightweight scikit-learn logistic router trained on your own trace logs.
- Expose an **OpenAI-compatible proxy endpoint** (`/v1/chat/completions`) so any existing app can drop GateFlow in via `OPENAI_BASE_URL`.
