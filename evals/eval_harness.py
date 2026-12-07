"""Offline evaluation suite for the BookBotLM AI Agent Harness."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.clients import LLMResponse, ToolCallRequest
from app.config import Settings
from app.harness import AgentHarness
from app.knowledge import KnowledgeBase
from app.memory import MemoryStore
from embedding_pipeline import add_text_pages


def _keyword_embed(text: str, _task_type: str = "RETRIEVAL_QUERY") -> list[float]:
    """Deterministic 4D toy embedding for offline retrieval evaluation."""
    lowered = text.lower()
    vec = [
        1.0 if any(w in lowered for w in ("harness", "bucle", "agente", "herramienta")) else 0.05,
        1.0 if any(w in lowered for w in ("qdrant", "vector", "coleccion", "chunk")) else 0.05,
        1.0 if any(w in lowered for w in ("telegram", "webhook", "mensaje", "4096")) else 0.05,
        1.0 if any(w in lowered for w in ("memoria", "sqlite", "compactacion")) else 0.05,
    ]
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class EvalScriptedLLM:
    """Deterministic scripted LLM that exercises real Qdrant retrieval tools."""

    def embed(self, text: str, task_type: str = "RETRIEVAL_QUERY") -> list[float]:
        return _keyword_embed(text, task_type)

    def generate_step(
        self,
        messages: list[dict[str, Any]],
        system_instruction: str,
        tools: list[Any],
    ) -> LLMResponse:
        last = messages[-1]
        if last["role"] == "user":
            query = last["content"]
            if query.lower().strip() in ("hola", "buenos dias"):
                return LLMResponse(text="Hola, ¿qué deseas consultar sobre tus libros?")
            return LLMResponse(
                text="",
                function_calls=[
                    ToolCallRequest(
                        name="search_documents",
                        args={"query": query, "limit": 3},
                    )
                ],
            )

        tool_results = last["tool_results"][0]["result"]
        passages = tool_results.get("passages", [])
        relevant = [p for p in passages if p.get("score", 0.0) >= 0.35]
        if not relevant:
            return LLMResponse(text="")

        top = relevant[0]
        return LLMResponse(
            text=f"Según el documento: {top['text']}",
        )

    def summarize_history(self, existing_summary: str, turns_text: str) -> str:
        return f"{existing_summary} | {turns_text}"[:500]


@dataclass(frozen=True)
class EvalCase:
    """Single offline evaluation scenario."""

    name: str
    query: str
    expected_substring: str
    expect_citations: bool


def run_evals() -> tuple[int, int]:
    """Run offline evaluation cases and print metrics."""
    settings = Settings(
        embedding_dimensions=4,
        min_retrieval_score=0.65,
        memory_db_path=":memory:",
    )
    qdrant = QdrantClient(":memory:")
    llm = EvalScriptedLLM()
    knowledge = KnowledgeBase(
        qdrant=qdrant,
        embed_fn=llm.embed,
        collection_name="eval_collection",
        vector_size=4,
    )
    add_text_pages(
        knowledge=knowledge,
        source_name="Manual Harness",
        pages=[
            (1, "Un AI Agent Harness envuelve al LLM con un bucle controlado y herramientas."),
            (2, "Qdrant almacena vectores de chunks con metadatos de página y fuente."),
            (3, "La memoria en SQLite compacta conversaciones largas automáticamente."),
        ],
    )

    harness = AgentHarness(
        settings=settings,
        llm=llm,
        knowledge=knowledge,
        memory=MemoryStore(db_path=":memory:"),
    )

    cases = [
        EvalCase(
            name="greeting_no_tool",
            query="hola",
            expected_substring="Hola",
            expect_citations=False,
        ),
        EvalCase(
            name="harness_definition_grounded",
            query="¿Qué es un AI Agent Harness y sus herramientas?",
            expected_substring="bucle controlado",
            expect_citations=True,
        ),
        EvalCase(
            name="memory_compaction_grounded",
            query="¿Cómo funciona la memoria en SQLite?",
            expected_substring="SQLite",
            expect_citations=True,
        ),
        EvalCase(
            name="out_of_domain_refusal",
            query="¿Cuál es la receta de la paella valenciana?",
            expected_substring="No encontré suficiente respaldo",
            expect_citations=False,
        ),
    ]

    passed = 0
    for case in cases:
        result = harness.run(case.query, session_id=f"eval:{case.name}")
        has_text = case.expected_substring.lower() in result.answer.lower()
        citations_ok = bool(result.citations) == case.expect_citations
        ok = has_text and citations_ok
        passed += int(ok)
        print(
            f"[{'PASS' if ok else 'FAIL'}] {case.name}: "
            f"iters={result.trace.iterations}, tools={result.trace.tool_calls_count}, "
            f"citations={result.citations}"
        )

    print(f"\nEval summary: {passed}/{len(cases)} cases passed")
    return passed, len(cases)


if __name__ == "__main__":
    ok_count, total_count = run_evals()
    sys.exit(0 if ok_count == total_count else 1)
