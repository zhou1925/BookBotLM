"""Input, rate-limit, prompt-injection, and grounding guardrails."""

from __future__ import annotations

import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|api\s+key|secrets?)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(in\s+)?developer\s+mode", re.IGNORECASE),
)

INSUFFICIENT_EVIDENCE_MSG = (
    "No encontré suficiente respaldo en tus documentos indexados para responder "
    "con seguridad. Puedes reformular la pregunta o verificar si el libro/tema "
    "correspondiente ya fue indexado."
)


@dataclass(frozen=True)
class GuardrailOutcome:
    """Result of an input guardrail validation."""

    allowed: bool
    sanitized_text: str
    reason: str | None = None
    flagged_injection: bool = False


class SlidingWindowRateLimiter:
    """In-memory per-session sliding-window rate limiter."""

    def __init__(self, max_requests: int = 20, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, session_id: str) -> bool:
        """Return True if the session may proceed, False if rate-limited."""
        if self.max_requests <= 0:
            return True

        now = time.monotonic()
        cutoff = now - self.window_seconds
        bucket = self._buckets[session_id]

        while bucket and bucket[0] < cutoff:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            return False

        bucket.append(now)
        return True


def validate_user_input(query: str, max_chars: int = 2000) -> GuardrailOutcome:
    """Clean and validate user input before sending it into the harness loop."""
    cleaned = _CONTROL_CHARS_RE.sub("", query or "").strip()
    if not cleaned:
        return GuardrailOutcome(
            allowed=False,
            sanitized_text="",
            reason="La consulta está vacía.",
        )

    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip()

    flagged = any(pattern.search(cleaned) for pattern in _INJECTION_PATTERNS)
    return GuardrailOutcome(
        allowed=True,
        sanitized_text=cleaned,
        flagged_injection=flagged,
    )


def sanitize_retrieved_text(text: str) -> str:
    """Escape XML-like delimiters so document chunks stay quarantined as data."""
    return (text or "").replace("</retrieved_context>", "[/retrieved_context]")


def format_citations(hits: list[dict]) -> list[str]:
    """Build deduplicated human-readable citations from retrieved chunks."""
    seen: set[tuple[str, int | str]] = set()
    citations: list[str] = []

    for hit in hits:
        source = str(hit.get("source") or "desconocido")
        page = hit.get("page")
        key = (source, page if page is not None else "?")
        if key in seen:
            continue
        seen.add(key)
        if page is not None:
            citations.append(f"{source} (pág. {page})")
        else:
            citations.append(source)

    return citations


def enforce_grounding(
    answer: str,
    retrieved_hits: list[dict],
    used_retrieval_tool: bool,
    min_score: float,
) -> tuple[str, list[str]]:
    """Verify retrieved evidence exists when retrieval was invoked and attach citations."""
    text = (answer or "").strip()
    if not text:
        return INSUFFICIENT_EVIDENCE_MSG, []

    if not used_retrieval_tool:
        return text, []

    strong_hits = [
        hit for hit in retrieved_hits if float(hit.get("score", 0.0)) >= min_score
    ]
    if not strong_hits:
        return INSUFFICIENT_EVIDENCE_MSG, []

    citations = format_citations(strong_hits)
    if citations and "Fuentes:" not in text and "Fuente:" not in text:
        sources_block = "\n".join(f"- {item}" for item in citations)
        text = f"{text}\n\nFuentes:\n{sources_block}"

    return text, citations
