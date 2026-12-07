"""Structured tracing and logging for the AI Agent Harness."""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure and return the package logger."""
    logger = logging.getLogger("bookbotlm.harness")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


logger = configure_logging()


@dataclass
class TraceStep:
    """Single step captured during an agent harness execution."""

    iteration: int
    kind: str  # "llm_call" | "tool_call" | "guardrail" | "compaction"
    detail: dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0


@dataclass
class HarnessTrace:
    """End-to-end execution trace for observability and evals."""

    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    session_id: str = "default"
    query_preview: str = ""
    steps: list[TraceStep] = field(default_factory=list)
    iterations: int = 0
    tool_calls_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    status: str = "started"
    error: str | None = None
    _started_at: float = field(default_factory=time.perf_counter, repr=False)
    latency_ms: float = 0.0

    def add_step(
        self,
        iteration: int,
        kind: str,
        detail: dict[str, Any] | None = None,
        duration_ms: float = 0.0,
    ) -> None:
        """Append a structured trace step."""
        self.steps.append(
            TraceStep(
                iteration=iteration,
                kind=kind,
                detail=detail or {},
                duration_ms=round(duration_ms, 2),
            )
        )

    def finish(self, status: str = "ok", error: str | None = None) -> None:
        """Finalize timing and emit structured JSON log."""
        self.status = status
        self.error = error
        self.latency_ms = round((time.perf_counter() - self._started_at) * 1000, 2)
        logger.info(json.dumps(self.to_dict(), ensure_ascii=False))

    def to_dict(self) -> dict[str, Any]:
        """Serialize trace to a JSON-safe dictionary."""
        payload = asdict(self)
        payload.pop("_started_at", None)
        return payload
