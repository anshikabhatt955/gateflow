"""Zero-dependency local web server for the GateFlow Studio dashboard."""

from __future__ import annotations

import json
import threading
import webbrowser
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any, Dict, List

from .benchmarks import run_benchmark
from .engine import GateFlowEngine
from .providers import SimulatedProvider
from .registry import ModelRegistry
from .router import AdaptiveRouter
from .types import ToolSpec


def _serialize_result(result: Any) -> Dict[str, Any]:
    return {
        "prompt": result.prompt,
        "domain": result.domain,
        "complexity": result.complexity,
        "strategy": result.strategy,
        "final_model": result.final_model,
        "final_provider": result.final_provider,
        "final_tier": result.final_tier,
        "text": result.text,
        "tool_calls": [asdict(tc) for tc in result.tool_calls],
        "total_cost_usd": result.total_cost_usd,
        "total_latency_ms": result.total_latency_ms,
        "total_input_tokens": result.total_input_tokens,
        "total_output_tokens": result.total_output_tokens,
        "escalations": result.escalations,
        "baseline_cost_usd": result.baseline_cost_usd,
        "savings_usd": result.savings_usd,
        "savings_pct": result.savings_pct,
        "passed_validation": result.passed_validation,
        "policy_note": result.policy_note,
        "budget_exceeded": result.budget_exceeded,
        "validation": asdict(result.validation) if result.validation else None,
        "attempts": [asdict(a) for a in result.attempts],
    }


class _StudioState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.registry = ModelRegistry.load_default()
        self.sim = SimulatedProvider(seed=42)
        self.router = AdaptiveRouter()
        self.engine = GateFlowEngine(
            registry=self.registry,
            providers={
                "ollama": self.sim,
                "openai": self.sim,
                "anthropic": self.sim,
                "gemini": self.sim,
            },
            router=self.router,
        )
        self.history: List[Dict[str, Any]] = []


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    state = _StudioState()
    html_bytes = (
        resources.files("gateflow.web")
        .joinpath("index.html")
        .read_text(encoding="utf-8")
        .encode("utf-8")
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: Any, status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if self.path == "/api/registry":
                models = [asdict(m) for m in state.registry.all_models(include_deprecated=True)]
                self._send_json({"models": models})
                return
            if self.path == "/api/state":
                with state.lock:
                    self._send_json(
                        {
                            "router_stats": state.router.snapshot(),
                            "history": state.history[-20:],
                        }
                    )
                return
            self._send_json({"error": "not found"}, status=404)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json({"error": "invalid JSON body"}, status=400)
                return

            if self.path == "/api/run":
                prompt = str(body.get("prompt", "")).strip()
                if not prompt:
                    self._send_json({"error": "prompt is required"}, status=400)
                    return
                strategy = body.get("strategy", "adaptive")
                local_only = bool(body.get("local_only", False))
                budget = body.get("budget_usd")
                budget_val = float(budget) if budget not in (None, "", 0) else None
                json_schema = None
                if body.get("require_json"):
                    json_schema = {
                        "type": "object",
                        "required": ["summary", "priority", "tags"],
                        "properties": {
                            "summary": {"type": "string"},
                            "priority": {"type": "string"},
                            "tags": {"type": "array"},
                        },
                    }
                tools = None
                if body.get("require_tool"):
                    tools = [
                        ToolSpec(
                            name="search_docs",
                            description="Search internal documentation",
                            required_args=["query", "limit"],
                            arg_types={"query": "string", "limit": "int"},
                        )
                    ]
                with state.lock:
                    res = state.engine.run_prompt(
                        prompt,
                        strategy=strategy,
                        local_only=local_only,
                        budget_usd=budget_val,
                        json_schema=json_schema,
                        tools=tools,
                    )
                    item = _serialize_result(res)
                    state.history.append(item)
                    self._send_json(
                        {
                            "result": item,
                            "router_stats": state.router.snapshot(),
                            "history": state.history[-20:],
                        }
                    )
                return

            if self.path == "/api/benchmark":
                seed = int(body.get("seed", 42))
                report = run_benchmark(seed=seed)
                self._send_json(report)
                return

            if self.path == "/api/reset":
                with state.lock:
                    state.router.reset()
                    state.history.clear()
                self._send_json({"ok": True})
                return

            self._send_json({"error": "not found"}, status=404)

    return ThreadingHTTPServer((host, port), Handler)


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    server = create_server(host=host, port=port)
    url = f"http://{host}:{port}"
    print(f"GateFlow Studio running at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down GateFlow Studio.")
    finally:
        server.server_close()
