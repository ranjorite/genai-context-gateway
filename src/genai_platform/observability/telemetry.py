"""Observability and tracing for token usage, cost, latency, and quality metrics."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from genai_platform.config import get_settings


@dataclass
class TraceEvent:
    """Single traced operation (enrichment, retrieval, or agent synthesis)."""

    timestamp: str
    operation: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    latency_ms: float
    groundedness_score: float | None = None
    guardrail_passed: bool = True
    metadata: dict[str, Any] | None = None


class TelemetryRecorder:
    """Records structured traces to JSONL and optionally MLflow."""

    def __init__(self, trace_path: Path | None = None, enable_mlflow: bool | None = None) -> None:
        cfg = get_settings()
        self.trace_path = trace_path or cfg.trace_log_path
        self.enable_mlflow = cfg.enable_mlflow if enable_mlflow is None else enable_mlflow
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        operation: str,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        estimated_cost_usd: float,
        latency_ms: float,
        groundedness_score: float | None = None,
        guardrail_passed: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> TraceEvent:
        event = TraceEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            operation=operation,
            provider=provider,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=estimated_cost_usd,
            latency_ms=latency_ms,
            groundedness_score=groundedness_score,
            guardrail_passed=guardrail_passed,
            metadata=metadata or {},
        )
        with self.trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(event)) + "\n")

        if self.enable_mlflow:
            self._log_mlflow(event)
        return event

    def _log_mlflow(self, event: TraceEvent) -> None:
        try:
            import mlflow

            mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
            with mlflow.start_run(run_name=event.operation):
                mlflow.log_params({"provider": event.provider, "model": event.model})
                mlflow.log_metrics(
                    {
                        "prompt_tokens": event.prompt_tokens,
                        "completion_tokens": event.completion_tokens,
                        "estimated_cost_usd": event.estimated_cost_usd,
                        "latency_ms": event.latency_ms,
                        "groundedness_score": event.groundedness_score or 0.0,
                    }
                )
        except Exception:
            # Never fail application requests if MLflow server is unavailable
            pass

    def summary(self) -> dict[str, Any]:
        """Compute aggregate token, cost, latency, and quality metrics."""
        if not self.trace_path.exists():
            return {
                "total_events": 0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_cost_usd": 0.0,
                "avg_latency_ms": 0.0,
                "avg_groundedness_score": None,
            }

        events = [
            json.loads(line)
            for line in self.trace_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not events:
            return {"total_events": 0}

        grounded_scores = [e["groundedness_score"] for e in events if e.get("groundedness_score") is not None]
        return {
            "total_events": len(events),
            "total_prompt_tokens": sum(e["prompt_tokens"] for e in events),
            "total_completion_tokens": sum(e["completion_tokens"] for e in events),
            "total_cost_usd": round(sum(e["estimated_cost_usd"] for e in events), 6),
            "avg_latency_ms": round(sum(e["latency_ms"] for e in events) / len(events), 2),
            "avg_groundedness_score": (
                round(sum(grounded_scores) / len(grounded_scores), 3) if grounded_scores else None
            ),
        }
