"""Two-stage validation engine: STRICT Hard Gates + Weighted Soft Scorers.

Core improvement over naive weighted-score gating (e.g. cascadeflow issues #199, #215):
- Fatal structural failures (invalid JSON, schema mismatch, hallucinated tool call,
  missing required tool arguments, truncated output, Python syntax errors) are HARD GATES.
- If ANY hard gate fails, validation FAILS immediately — high soft scores can NEVER
  mask a broken structured output or nonexistent tool call.
- Soft scorers (length fit, lexical alignment, token confidence with exact even/odd
  median math fixing #214, repetition penalty) only decide quality once hard gates pass.
"""

from __future__ import annotations

import ast
import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .types import (
    CustomGate,
    GateResult,
    GenerationRequest,
    GenerationResponse,
    ValidationReport,
)

_REFUSAL_PATTERNS = re.compile(
    r"\b(i cannot fulfill|i'm unable to complete|as an ai,? i cannot|"
    r"error: unable to generate|\[placeholder\]|todo: implement)\b",
    re.IGNORECASE,
)

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "into", "your",
        "what", "when", "where", "which", "about", "have", "will", "would",
        "could", "should", "write", "give", "make", "please", "using", "only",
        "valid", "json", "return", "output", "explain", "create", "build",
    }
)

_JSON_TYPE_MAP = {
    "string": str,
    "str": str,
    "integer": int,
    "int": int,
    "number": (int, float),
    "float": (int, float),
    "boolean": bool,
    "bool": bool,
    "array": list,
    "list": list,
    "object": dict,
    "dict": dict,
}


def median_confidence(logprobs: Sequence[float]) -> float:
    """Convert token logprobs to median probability in [0, 1].

    Correctly averages the two middle elements when len(logprobs) is even
    (fixes off-by-one median bugs like cascadeflow #214).
    """
    if not logprobs:
        return 0.0
    probs = sorted(math.exp(min(lp, 0.0)) for lp in logprobs)
    n = len(probs)
    mid = n // 2
    if n % 2 == 1:
        return probs[mid]
    return (probs[mid - 1] + probs[mid]) / 2.0


def _extract_json(text: str) -> Tuple[Optional[Any], str]:
    """Parse raw JSON or a ```json ... ``` fenced block."""
    stripped = text.strip()
    if stripped.startswith("```"):
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped, re.IGNORECASE)
        if m:
            stripped = m.group(1).strip()
    try:
        return json.loads(stripped), ""
    except json.JSONDecodeError as exc:
        return None, str(exc)


def _check_type(value: Any, expected_name: str) -> bool:
    expected = _JSON_TYPE_MAP.get(expected_name.lower())
    if expected is None:
        return True
    # Note: in Python bool is a subclass of int — reject bool for int/number!
    if expected_name.lower() in ("int", "integer", "float", "number") and isinstance(
        value, bool
    ):
        return False
    return isinstance(value, expected)


def _validate_json_schema(data: Any, schema: Dict[str, Any]) -> Tuple[bool, str]:
    expected_type = schema.get("type")
    if expected_type and not _check_type(data, expected_type):
        return False, f"expected {expected_type}, got {type(data).__name__}"

    if isinstance(data, dict):
        required = schema.get("required", [])
        missing = [k for k in required if k not in data]
        if missing:
            return False, f"missing required keys: {missing}"

        props = schema.get("properties", {})
        for key, prop_schema in props.items():
            if key not in data:
                continue
            ptype = prop_schema.get("type")
            if ptype and not _check_type(data[key], ptype):
                return (
                    False,
                    f"field '{key}' expected {ptype}, got {type(data[key]).__name__}",
                )
            enum = prop_schema.get("enum")
            if enum is not None and data[key] not in enum:
                return False, f"field '{key}'={data[key]!r} not in enum {enum}"

    return True, "schema satisfied"


def _extract_python_blocks(text: str) -> List[str]:
    return [
        m.group(1).strip()
        for m in re.finditer(r"```python\s*([\s\S]*?)```", text, re.IGNORECASE)
        if m.group(1).strip()
    ]


class TwoStageValidator:
    """Evaluates hard gates (must-pass) and soft scorers (weighted quality)."""

    def __init__(
        self,
        soft_threshold: float = 0.65,
        custom_gates: Optional[List[CustomGate]] = None,
    ) -> None:
        self.soft_threshold = soft_threshold
        self.custom_gates = list(custom_gates or [])

    def validate(
        self, request: GenerationRequest, response: GenerationResponse
    ) -> ValidationReport:
        checks: List[GateResult] = []

        # ── STAGE 1: HARD GATES (any failure forces immediate rejection) ──
        text = (response.text or "").strip()
        non_empty = bool(text) or bool(response.tool_calls)
        checks.append(
            GateResult(
                name="non_empty",
                kind="hard",
                passed=non_empty,
                score=1.0 if non_empty else 0.0,
                reason="ok" if non_empty else "empty response and no tool calls",
            )
        )

        truncated = response.finish_reason == "length"
        checks.append(
            GateResult(
                name="not_truncated",
                kind="hard",
                passed=not truncated,
                score=0.0 if truncated else 1.0,
                reason="finish_reason=length (truncated)" if truncated else "ok",
            )
        )

        refused = bool(_REFUSAL_PATTERNS.search(text))
        checks.append(
            GateResult(
                name="no_refusal_or_stub",
                kind="hard",
                passed=not refused,
                score=0.0 if refused else 1.0,
                reason="detected refusal/placeholder stub" if refused else "ok",
            )
        )

        # JSON + Schema hard gate
        if request.json_schema is not None:
            parsed, err = _extract_json(text)
            if err:
                checks.append(
                    GateResult(
                        name="json_valid",
                        kind="hard",
                        passed=False,
                        score=0.0,
                        reason=f"invalid JSON: {err}",
                    )
                )
            else:
                checks.append(
                    GateResult(
                        name="json_valid",
                        kind="hard",
                        passed=True,
                        score=1.0,
                        reason="valid JSON",
                    )
                )
                schema_ok, schema_msg = _validate_json_schema(parsed, request.json_schema)
                checks.append(
                    GateResult(
                        name="json_schema",
                        kind="hard",
                        passed=schema_ok,
                        score=1.0 if schema_ok else 0.0,
                        reason=schema_msg,
                    )
                )

        # Tool-call structural hard gate
        if request.tools:
            allowed = {t.name: t for t in request.tools}
            if not response.tool_calls:
                checks.append(
                    GateResult(
                        name="tool_call_present",
                        kind="hard",
                        passed=False,
                        score=0.0,
                        reason="expected at least one tool call",
                    )
                )
            else:
                for call in response.tool_calls:
                    if call.name not in allowed:
                        checks.append(
                            GateResult(
                                name="tool_call_exists",
                                kind="hard",
                                passed=False,
                                score=0.0,
                                reason=f"hallucinated tool '{call.name}' (allowed: {sorted(allowed)})",
                            )
                        )
                        continue
                    spec = allowed[call.name]
                    missing = [a for a in spec.required_args if a not in call.arguments]
                    if missing:
                        checks.append(
                            GateResult(
                                name="tool_call_args",
                                kind="hard",
                                passed=False,
                                score=0.0,
                                reason=f"tool '{call.name}' missing required args: {missing}",
                            )
                        )
                        continue
                    bad_type = None
                    for arg_name, exp_type in spec.arg_types.items():
                        if arg_name in call.arguments and not _check_type(
                            call.arguments[arg_name], exp_type
                        ):
                            bad_type = (
                                f"tool '{call.name}' arg '{arg_name}' expected "
                                f"{exp_type}, got {type(call.arguments[arg_name]).__name__}"
                            )
                            break
                    checks.append(
                        GateResult(
                            name="tool_call_valid",
                            kind="hard",
                            passed=bad_type is None,
                            score=1.0 if bad_type is None else 0.0,
                            reason=bad_type or f"tool '{call.name}' valid",
                        )
                    )

        # Python syntax hard gate for fenced Python blocks
        py_blocks = _extract_python_blocks(text)
        if py_blocks:
            syntax_err = ""
            for block in py_blocks:
                try:
                    ast.parse(block)
                except SyntaxError as exc:
                    syntax_err = f"line {exc.lineno}: {exc.msg}"
                    break
            checks.append(
                GateResult(
                    name="python_syntax",
                    kind="hard",
                    passed=not syntax_err,
                    score=0.0 if syntax_err else 1.0,
                    reason=syntax_err or "ast.parse passed",
                )
            )

        # User-defined hard or soft gates
        for gate in self.custom_gates:
            checks.append(gate(request, response))

        # ── STAGE 2: SOFT SCORERS (weighted 0..1) ──
        weights: Dict[str, float] = {}

        # Length adequacy
        if response.tool_calls and not text:
            len_score, len_reason = 1.0, "tool-only response"
        elif request.json_schema is not None:
            len_score = 1.0 if len(text) >= 2 else 0.0
            len_reason = f"{len(text)} chars"
        else:
            chars = len(text)
            if chars < 12:
                len_score, len_reason = 0.2, f"very short ({chars} chars)"
            elif chars < 35:
                len_score, len_reason = 0.65, f"concise ({chars} chars)"
            else:
                len_score, len_reason = 1.0, f"{chars} chars"
        checks.append(GateResult("length_fit", "soft", len_score >= 0.5, len_score, len_reason))
        weights["length_fit"] = 0.25

        # Lexical intent alignment (skipped for pure tool calls)
        if response.tool_calls and not text:
            align_score, align_reason = 1.0, "n/a (tool call)"
        else:
            prompt_terms = {
                w
                for w in re.findall(r"[a-zA-Z]{4,}", request.prompt.lower())
                if w not in _STOPWORDS
            }
            if not prompt_terms:
                align_score, align_reason = 0.85, "general short prompt"
            else:
                resp_lower = text.lower()
                hits = sum(1 for w in prompt_terms if w in resp_lower)
                ratio = hits / len(prompt_terms)
                # Reasonable overlap is >= 0.35 for natural paraphrasing
                align_score = round(min(1.0, 0.35 + ratio * 1.1), 3)
                align_reason = f"{hits}/{len(prompt_terms)} key terms matched"
        checks.append(
            GateResult("intent_alignment", "soft", align_score >= 0.5, align_score, align_reason)
        )
        weights["intent_alignment"] = 0.30

        # Repetition / degeneration penalty
        words = re.findall(r"\w+", text.lower())
        if len(words) >= 12:
            bigrams = list(zip(words, words[1:]))
            uniq_ratio = len(set(bigrams)) / len(bigrams)
            rep_score = round(min(1.0, uniq_ratio / 0.75), 3)
            rep_reason = f"bigram uniqueness {uniq_ratio:.2f}"
        else:
            rep_score, rep_reason = 1.0, "short text"
        checks.append(
            GateResult("no_repetition", "soft", rep_score >= 0.6, rep_score, rep_reason)
        )
        weights["no_repetition"] = 0.20

        # Confidence from token logprobs (exact median) OR explicit provider metadata
        if response.token_logprobs:
            conf = median_confidence(response.token_logprobs)
            conf_reason = f"median logprob confidence={conf:.3f} (n={len(response.token_logprobs)})"
            checks.append(GateResult("confidence", "soft", conf >= 0.55, round(conf, 3), conf_reason))
            weights["confidence"] = 0.25
        elif "confidence" in response.metadata:
            conf = float(response.metadata["confidence"])
            checks.append(
                GateResult(
                    "confidence",
                    "soft",
                    conf >= 0.55,
                    round(max(0.0, min(1.0, conf)), 3),
                    f"model confidence={conf:.3f}",
                )
            )
            weights["confidence"] = 0.25

        hard_checks = [c for c in checks if c.kind == "hard"]
        failed_hard = [c.name for c in hard_checks if not c.passed]
        hard_passed = len(failed_hard) == 0

        soft_checks = [c for c in checks if c.kind == "soft"]
        total_w = sum(weights.get(c.name, 0.2) for c in soft_checks) or 1.0
        soft_score = round(
            sum(c.score * weights.get(c.name, 0.2) for c in soft_checks) / total_w, 3
        )

        # CRITICAL INVARIANT: hard gate failure CANNOT be overridden by soft score.
        passed = hard_passed and (soft_score >= self.soft_threshold)

        if not hard_passed:
            summary = f"HARD GATE FAILED: {', '.join(failed_hard)} (soft={soft_score:.2f} ignored)"
        elif not passed:
            summary = f"soft score {soft_score:.2f} < threshold {self.soft_threshold:.2f}"
        else:
            summary = f"passed (all {len(hard_checks)} hard gates, soft={soft_score:.2f})"

        return ValidationReport(
            passed=passed,
            hard_passed=hard_passed,
            soft_score=soft_score,
            soft_threshold=self.soft_threshold,
            failed_hard_gates=failed_hard,
            checks=checks,
            summary=summary,
        )
