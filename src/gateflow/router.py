"""Online adaptive pre-router that avoids hopeless cheap-model drafts.

Why this beats pure speculative cascading:
- Pure cascading always tries Tier 0/1 first. When a prompt domain (e.g. complex reasoning
  or strict tool calling) fails 80% of the time on the cheap model, the user pays BOTH
  the draft latency AND the flagship latency every single time.
- AdaptiveRouter tracks empirical pass rate, latency, and cost per (domain, model_id)
  using a smoothed Beta posterior (Laplace-smoothed prior) so it can skip straight to
  a stronger tier once expected savings turn negative.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .types import Domain, ModelSpec, Strategy


@dataclass
class ArmStats:
    """Empirical performance of one model on one domain."""

    successes: int = 0
    failures: int = 0
    total_latency_ms: float = 0.0
    total_cost_usd: float = 0.0

    @property
    def trials(self) -> int:
        return self.successes + self.failures

    @property
    def pass_rate(self) -> float:
        # Mild Beta(1, 1) Laplace smoothing prevents premature overfitting at n=1.
        return (self.successes + 1.0) / (self.trials + 2.0)

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.trials if self.trials else 0.0

    @property
    def avg_cost_usd(self) -> float:
        return self.total_cost_usd / self.trials if self.trials else 0.0


class AdaptiveRouter:
    """Chooses the starting tier & skips hopeless drafts based on observed history."""

    def __init__(
        self,
        min_trials_to_skip: int = 3,
        skip_pass_threshold: float = 0.30,
        high_complexity_skip: float = 0.85,
        stats_path: Optional[str | Path] = None,
    ) -> None:
        self.min_trials_to_skip = min_trials_to_skip
        self.skip_pass_threshold = skip_pass_threshold
        self.high_complexity_skip = high_complexity_skip
        self.stats_path = Path(stats_path) if stats_path else None
        self._stats: Dict[str, ArmStats] = {}
        if self.stats_path and self.stats_path.exists():
            self.load(self.stats_path)

    @staticmethod
    def _key(domain: Domain, model_id: str) -> str:
        return f"{domain}::{model_id}"

    def record(
        self,
        domain: Domain,
        model_id: str,
        passed: bool,
        latency_ms: float,
        cost_usd: float,
    ) -> None:
        key = self._key(domain, model_id)
        arm = self._stats.setdefault(key, ArmStats())
        if passed:
            arm.successes += 1
        else:
            arm.failures += 1
        arm.total_latency_ms += latency_ms
        arm.total_cost_usd += cost_usd

    def get_stats(self, domain: Domain, model_id: str) -> ArmStats:
        return self._stats.get(self._key(domain, model_id), ArmStats())

    def should_skip(
        self,
        spec: ModelSpec,
        domain: Domain,
        complexity: float,
        strategy: Strategy,
        is_last: bool,
    ) -> Tuple[bool, str]:
        """Decide whether to skip a draft model before calling it."""
        if is_last:
            return False, ""
        if strategy == "speculative":
            return False, ""
        if strategy == "direct":
            # Pick the predicted best tier upfront: high complexity jumps higher.
            if complexity >= 0.72 and spec.tier < 2:
                return True, f"direct route: complexity {complexity:.2f} → flagship"
            if complexity >= 0.42 and spec.tier == 0:
                return True, f"direct route: complexity {complexity:.2f} → mid tier"
            return False, ""

        # Adaptive strategy: skip drafts whose empirical pass rate is hopeless.
        # Higher tiers (Tier 1) are much cheaper than flagship (Tier 2), so use a
        # tighter skip bar on Tier 1 unless it is genuinely failing most calls.
        arm = self.get_stats(domain, spec.id)
        threshold = (
            self.skip_pass_threshold if spec.tier == 0 else min(self.skip_pass_threshold, 0.25)
        )
        if arm.trials >= self.min_trials_to_skip and arm.pass_rate < threshold:
            return (
                True,
                f"adaptive skip: {spec.id} pass_rate={arm.pass_rate:.0%} "
                f"over {arm.trials} '{domain}' runs",
            )
        if complexity >= self.high_complexity_skip and spec.tier == 0:
            return True, f"adaptive skip: complexity {complexity:.2f} ≥ {self.high_complexity_skip:.2f}"
        return False, ""

    def snapshot(self) -> Dict[str, Dict[str, float]]:
        """Return JSON-serializable summary table for dashboard/inspection."""
        out: Dict[str, Dict[str, float]] = {}
        for key, arm in sorted(self._stats.items()):
            out[key] = {
                "trials": arm.trials,
                "successes": arm.successes,
                "failures": arm.failures,
                "pass_rate": round(arm.pass_rate, 3),
                "avg_latency_ms": round(arm.avg_latency_ms, 1),
                "avg_cost_usd": round(arm.avg_cost_usd, 6),
            }
        return out

    def reset(self) -> None:
        self._stats.clear()

    def save(self, path: Optional[str | Path] = None) -> None:
        target = Path(path) if path else self.stats_path
        if not target:
            return
        data = {k: asdict(v) for k, v in self._stats.items()}
        target.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load(self, path: str | Path) -> None:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        self._stats = {k: ArmStats(**v) for k, v in raw.items()}

    def plan_chain(
        self,
        chain: List[ModelSpec],
        domain: Domain,
        complexity: float,
        strategy: Strategy,
    ) -> List[Tuple[ModelSpec, bool, str]]:
        """Return [(spec, skipped, reason), ...] for transparency/tracing."""
        plan = []
        for idx, spec in enumerate(chain):
            is_last = idx == len(chain) - 1
            skip, reason = self.should_skip(spec, domain, complexity, strategy, is_last)
            plan.append((spec, skip, reason))
        return plan
