"""Fast, zero-dependency domain and complexity classifier (< 1ms overhead)."""

from __future__ import annotations

import re
from typing import Tuple

from .types import Domain, GenerationRequest

_CODE_PATTERNS = re.compile(
    r"\b(python|javascript|typescript|rust|golang|sql|regex|function|class|def |"
    r"refactor|bug|debug|stack ?trace|compile|algorithm|binary search|api endpoint|"
    r"dockerfile|pytest|unittest|html|css|react|async|await)\b|```",
    re.IGNORECASE,
)

_MATH_PATTERNS = re.compile(
    r"\b(solve|equation|integral|derivative|matrix|eigenvalue|probability|"
    r"variance|theorem|proof|factorial|combinatorics|modulo|prime|sum of|"
    r"percentage|calculate|compute|arithmetic)\b|[=+\-*/^]\s*\d",
    re.IGNORECASE,
)

_REASONING_PATTERNS = re.compile(
    r"\b(architect|trade-?off|compare and contrast|multi-step|step by step|"
    r"design a distributed|consensus|root cause|security audit|"
    r"threat model|policy analysis|legal|medical|compliance|diagnose|strategy|"
    r"why does .* fail|scale to \d+)\b",
    re.IGNORECASE,
)

_JSON_PATTERNS = re.compile(
    r"\b(json|schema|structured output|extract .* fields|parse into|"
    r"return only valid json)\b",
    re.IGNORECASE,
)


def classify_request(request: GenerationRequest) -> Tuple[Domain, float]:
    """Classify a request into (domain, complexity in [0.0, 1.0]).

    Explicit request constraints (tools, json_schema) take priority over
    surface keyword matching because they determine required hard gates.
    """
    text = request.prompt.strip()
    lower = text.lower()

    # Priority 1: explicit contracts
    if request.tools:
        domain: Domain = "tool_use"
    elif request.json_schema is not None or _JSON_PATTERNS.search(text):
        domain = "json"
    elif _REASONING_PATTERNS.search(text):
        domain = "reasoning"
    elif _CODE_PATTERNS.search(text):
        domain = "code"
    elif _MATH_PATTERNS.search(text):
        domain = "math"
    else:
        domain = "simple"

    # Estimate complexity score [0.0, 1.0]
    score = 0.15
    length = len(text)
    if length > 80:
        score += 0.10
    if length > 200:
        score += 0.15
    if length > 450:
        score += 0.15

    # Multi-requirement cues
    req_cues = sum(
        1
        for kw in (
            "must",
            "constraint",
            "without",
            "ensure",
            "include",
            "edge case",
            "time complexity",
            "space complexity",
            "validate",
            "handle",
        )
        if kw in lower
    )
    score += min(req_cues * 0.08, 0.28)

    # Inherent domain baseline
    domain_bump = {
        "simple": 0.0,
        "json": 0.12,
        "math": 0.18,
        "code": 0.22,
        "tool_use": 0.25,
        "reasoning": 0.35,
    }[domain]
    score += domain_bump

    # Multiple numbered items / newlines indicate compound task
    if len(re.findall(r"(^|\n)\s*(\d+\.|- |\* )", text)) >= 2:
        score += 0.12

    return domain, round(min(max(score, 0.0), 1.0), 3)
