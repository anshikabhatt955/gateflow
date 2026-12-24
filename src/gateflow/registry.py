"""Data-driven model registry with longest-prefix matching and param sanitization.

Addresses common cascading-runtime bugs:
- Hardcoded / retired model IDs breaking presets (loaded from models.json instead).
- First-match prefix pricing errors (uses longest-prefix match so 'gpt-5-mini-2026-01'
  matches 'gpt-5-mini', never 'gpt-5').
- Sending unsupported 'temperature' to models that reject it with HTTP 400.
"""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .types import GenerationRequest, ModelSpec


class ModelRegistry:
    """Loads, queries, filters, and resolves model capabilities & pricing."""

    def __init__(self, models: Optional[Iterable[ModelSpec]] = None) -> None:
        self._models: Dict[str, ModelSpec] = {}
        if models is not None:
            for m in models:
                self.register(m)

    @classmethod
    def load_default(cls) -> "ModelRegistry":
        """Load the bundled data-driven registry JSON."""
        data_file = resources.files("gateflow.data").joinpath("models.json")
        payload = json.loads(data_file.read_text(encoding="utf-8"))
        return cls.from_dict(payload)

    @classmethod
    def from_json(cls, path: str | Path) -> "ModelRegistry":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ModelRegistry":
        models = [ModelSpec(**entry) for entry in payload.get("models", [])]
        return cls(models)

    def register(self, spec: ModelSpec) -> None:
        self._models[spec.id] = spec

    def all_models(self, include_deprecated: bool = False) -> List[ModelSpec]:
        items = list(self._models.values())
        if not include_deprecated:
            items = [m for m in items if not m.deprecated]
        return sorted(items, key=lambda m: (m.tier, m.output_cost_per_1m, m.id))

    def get(self, model_id: str) -> Optional[ModelSpec]:
        """Resolve a model ID via exact match or LONGEST prefix match.

        Example:
            Registry contains 'gpt-5' and 'gpt-5-mini'.
            get('gpt-5-mini-2026-03-01') -> 'gpt-5-mini' (length 10 beats length 5).
        """
        if model_id in self._models:
            return self._models[model_id]

        normalized = model_id.lower()
        best_match: Optional[ModelSpec] = None
        best_len = -1
        for key, spec in self._models.items():
            key_low = key.lower()
            if normalized.startswith(key_low) and len(key_low) > best_len:
                best_match = spec
                best_len = len(key_low)
        return best_match

    def estimate_cost(
        self, model_id: str, input_tokens: int, output_tokens: int
    ) -> Tuple[float, Optional[str]]:
        """Estimate USD cost using longest-prefix lookup.

        Returns (cost_usd, matched_spec_id). Returns (0.0, None) if unknown.
        """
        spec = self.get(model_id)
        if spec is None:
            return 0.0, None
        return spec.estimate_cost(input_tokens, output_tokens), spec.id

    def select_chain(
        self,
        *,
        allow_providers: Optional[Iterable[str]] = None,
        local_only: bool = False,
        require_tools: bool = False,
        require_json_mode: bool = False,
        include_deprecated: bool = False,
        max_tier: int = 2,
    ) -> List[ModelSpec]:
        """Build an ordered low→high tier model chain obeying policy constraints."""
        allowed = {p.lower() for p in allow_providers} if allow_providers else None
        candidates = []
        for m in self.all_models(include_deprecated=include_deprecated):
            if m.tier > max_tier:
                continue
            if local_only and not m.local:
                continue
            if allowed is not None and m.provider.lower() not in allowed:
                continue
            if require_tools and not m.supports_tools:
                continue
            if require_json_mode and not m.supports_json_mode:
                continue
            candidates.append(m)

        # Pick the cheapest healthy representative per tier for clean escalation.
        by_tier: Dict[int, ModelSpec] = {}
        for m in candidates:
            existing = by_tier.get(m.tier)
            if existing is None or (m.output_cost_per_1m, m.avg_latency_ms) < (
                existing.output_cost_per_1m,
                existing.avg_latency_ms,
            ):
                by_tier[m.tier] = m
        return [by_tier[t] for t in sorted(by_tier)]

    def sanitize_params(
        self, spec: ModelSpec, request: GenerationRequest
    ) -> Dict[str, Any]:
        """Build provider-safe request parameters according to model capabilities."""
        params: Dict[str, Any] = {
            "model": spec.id,
            "max_tokens": min(request.max_tokens, spec.max_output_tokens),
        }
        if request.temperature is not None and spec.supports_temperature:
            params["temperature"] = request.temperature
        if request.json_schema and spec.supports_json_mode:
            params["response_format"] = "json"
        if request.tools and spec.supports_tools:
            params["tools"] = [t.name for t in request.tools]
        return params
