"""Unified Gemini (google-genai) and Qdrant client wrappers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from qdrant_client import QdrantClient

from app.config import Settings


@dataclass(frozen=True)
class ToolCallRequest:
    """Normalized tool invocation requested by an LLM."""

    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LLMResponse:
    """Normalized model response for a single harness iteration."""

    text: str
    function_calls: list[ToolCallRequest] = field(default_factory=list)
    raw_content: Any = None
    input_tokens: int = 0
    output_tokens: int = 0


class LLMProvider(Protocol):
    """Protocol implemented by GeminiClient and test doubles."""

    def embed(self, text: str, task_type: str = "RETRIEVAL_QUERY") -> list[float]:
        """Return an embedding vector for text."""

    def generate_step(
        self,
        messages: list[dict[str, Any]],
        system_instruction: str,
        tools: list[Callable[..., Any]],
    ) -> LLMResponse:
        """Run one model generation step in the harness loop."""

    def summarize_history(self, existing_summary: str, turns_text: str) -> str:
        """Compact older conversation turns into a short summary."""


class GeminiProvider:
    """Google GenAI SDK wrapper supporting embeddings and manual tool loops."""

    def __init__(self, settings: Settings) -> None:
        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(api_key=settings.gemini_api_key)
        self._llm_model = settings.llm_model
        self._embedding_model = settings.embedding_model

    def embed(self, text: str, task_type: str = "RETRIEVAL_QUERY") -> list[float]:
        """Generate an embedding vector via Gemini."""
        response = self._client.models.embed_content(
            model=self._embedding_model,
            contents=text,
            config=self._types.EmbedContentConfig(task_type=task_type),
        )
        return list(response.embeddings[0].values)

    def generate_step(
        self,
        messages: list[dict[str, Any]],
        system_instruction: str,
        tools: list[Callable[..., Any]],
    ) -> LLMResponse:
        """Execute one generation step with automatic function calling disabled."""
        types = self._types
        contents = self._build_contents(messages)

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=tools if tools else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
            temperature=0.2,
        )

        response = self._client.models.generate_content(
            model=self._llm_model,
            contents=contents,
            config=config,
        )

        calls: list[ToolCallRequest] = []
        if getattr(response, "function_calls", None):
            for fc in response.function_calls:
                calls.append(
                    ToolCallRequest(
                        name=str(fc.name),
                        args=dict(fc.args) if fc.args else {},
                    )
                )

        raw_content = None
        if getattr(response, "candidates", None):
            raw_content = response.candidates[0].content

        usage = getattr(response, "usage_metadata", None)
        input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)

        return LLMResponse(
            text=getattr(response, "text", None) or "",
            function_calls=calls,
            raw_content=raw_content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    def summarize_history(self, existing_summary: str, turns_text: str) -> str:
        """Summarize older conversation turns concisely."""
        prompt = (
            "Resume brevemente en español los puntos clave y entidades de esta "
            "conversación para conservar contexto útil en siguientes preguntas.\n\n"
            f"Resumen previo:\n{existing_summary or '(ninguno)'}\n\n"
            f"Turnos a compactar:\n{turns_text}"
        )
        response = self._client.models.generate_content(
            model=self._llm_model,
            contents=prompt,
        )
        return (getattr(response, "text", None) or "").strip()

    def _build_contents(self, messages: list[dict[str, Any]]) -> list[Any]:
        """Convert normalized harness messages into google-genai Content objects."""
        types = self._types
        contents: list[Any] = []

        for msg in messages:
            role = msg["role"]
            if role == "model_raw":
                contents.append(msg["raw_content"])
            elif role == "tool":
                parts = [
                    types.Part.from_function_response(
                        name=item["name"],
                        response={"result": item["result"]},
                    )
                    for item in msg["tool_results"]
                ]
                contents.append(types.Content(role="tool", parts=parts))
            else:
                mapped_role = "model" if role == "assistant" else "user"
                contents.append(
                    types.Content(
                        role=mapped_role,
                        parts=[types.Part.from_text(text=msg["content"])],
                    )
                )

        return contents


def create_qdrant_client(settings: Settings) -> QdrantClient:
    """Create a configured QdrantClient instance."""
    kwargs: dict[str, Any] = {"url": settings.qdrant_url}
    if settings.qdrant_api_key:
        kwargs["api_key"] = settings.qdrant_api_key
    return QdrantClient(**kwargs)
