"""GateFlow: Hard-gated, adaptive model-cascading runtime for AI agents."""

from .benchmarks import default_benchmark_tasks, run_benchmark
from .classifier import classify_request
from .engine import GateFlowEngine
from .harness import RunPolicy, RunSession, run
from .providers import (
    BaseProvider,
    OpenAICompatibleProvider,
    ProviderError,
    SimulatedProvider,
    build_default_providers,
)
from .registry import ModelRegistry
from .router import AdaptiveRouter
from .types import (
    AttemptRecord,
    CascadeResult,
    Domain,
    GateResult,
    GenerationRequest,
    GenerationResponse,
    ModelSpec,
    Strategy,
    ToolCall,
    ToolSpec,
    ValidationReport,
)
from .validators import TwoStageValidator, median_confidence

__version__ = "0.1.0"

__all__ = [
    "AdaptiveRouter",
    "AttemptRecord",
    "BaseProvider",
    "CascadeResult",
    "Domain",
    "GateFlowEngine",
    "GateResult",
    "GenerationRequest",
    "GenerationResponse",
    "ModelRegistry",
    "ModelSpec",
    "OpenAICompatibleProvider",
    "ProviderError",
    "RunPolicy",
    "RunSession",
    "SimulatedProvider",
    "Strategy",
    "ToolCall",
    "ToolSpec",
    "TwoStageValidator",
    "ValidationReport",
    "build_default_providers",
    "classify_request",
    "default_benchmark_tasks",
    "median_confidence",
    "run",
    "run_benchmark",
]
