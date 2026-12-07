"""Agent tools exposed through the harness runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from app.knowledge import KnowledgeBase


@dataclass
class ToolRunSession:
    """Tracks tool calls and retrieved evidence for a single harness execution."""

    knowledge: KnowledgeBase
    min_score: float = 0.35
    default_top_k: int = 5
    used_retrieval_tool: bool = False
    retrieved_hits: list[dict[str, Any]] = field(default_factory=list)

    def build_tools(self) -> list[Callable[..., Any]]:
        """Return bound tool functions with clear schemas/docstrings for the LLM."""
        session = self

        def search_documents(
            query: str,
            source: str | None = None,
            limit: int = session.default_top_k,
        ) -> dict[str, Any]:
            """Search indexed books and documents semantically for relevant passages.

            Args:
                query: Focused search query describing the concept or question.
                source: Optional exact document/book name to filter results.
                limit: Number of passages to return (1-10).
            """
            session.used_retrieval_tool = True
            hits = session.knowledge.search_documents(
                query=query,
                source=source,
                limit=limit,
            )
            session.retrieved_hits.extend(hits)
            relevant = [
                h for h in hits if float(h.get("score", 0.0)) >= session.min_score
            ]
            return {
                "total_hits": len(hits),
                "relevant_hits": len(relevant),
                "min_score_threshold": session.min_score,
                "passages": hits,
            }

        def get_page_context(
            source: str,
            page: int,
            window: int = 1,
        ) -> dict[str, Any]:
            """Read surrounding pages around a specific page in a known document.

            Args:
                source: Exact name of the book or document.
                page: 1-based page number to inspect.
                window: Number of neighboring pages before and after to include (0-3).
            """
            session.used_retrieval_tool = True
            chunks = session.knowledge.get_page_context(
                source=source,
                page=page,
                window=window,
            )
            session.retrieved_hits.extend(chunks)
            return {
                "source": source,
                "center_page": page,
                "passages": chunks,
            }

        def list_sources() -> dict[str, Any]:
            """List all books and documents currently indexed in the knowledge base."""
            sources = session.knowledge.list_sources()
            return {"sources": sources, "count": len(sources)}

        return [search_documents, get_page_context, list_sources]

    def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a tool call safely by name."""
        dispatch = {fn.__name__: fn for fn in self.build_tools()}
        tool_fn = dispatch.get(name)
        if tool_fn is None:
            return {"error": f"Unknown tool: {name}"}

        try:
            return tool_fn(**args)
        except TypeError as exc:
            return {"error": f"Invalid arguments for {name}: {exc}"}
        except Exception as exc:
            return {"error": f"Tool execution error in {name}: {exc}"}
