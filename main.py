"""FastAPI entrypoint for BookBotLM AI Agent Harness."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from app.clients import GeminiProvider, create_qdrant_client
from app.config import Settings, get_settings
from app.harness import AgentHarness
from app.knowledge import KnowledgeBase
from app.memory import MemoryStore
from app.telegram import handle_telegram_update, verify_telegram_secret


class ChatRequest(BaseModel):
    """Payload for POST /chat."""

    query: str = Field(..., min_length=1, max_length=4000)
    session_id: str = Field(default="api-default", min_length=1, max_length=128)


def build_harness(settings: Settings) -> AgentHarness:
    """Construct production AgentHarness dependencies from settings."""
    settings.validate_core(require_telegram=False)
    llm = GeminiProvider(settings)
    qdrant = create_qdrant_client(settings)
    knowledge = KnowledgeBase(
        qdrant=qdrant,
        embed_fn=llm.embed,
        collection_name=settings.collection_name,
        vector_size=settings.embedding_dimensions,
    )
    memory = MemoryStore(
        db_path=settings.memory_db_path,
        max_recent_turns=settings.max_recent_turns,
        compaction_trigger_turns=settings.compaction_trigger_turns,
    )
    return AgentHarness(
        settings=settings,
        llm=llm,
        knowledge=knowledge,
        memory=memory,
    )


def create_app(
    settings: Settings | None = None,
    harness: AgentHarness | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        active_settings = settings or get_settings()
        fastapi_app.state.settings = active_settings
        fastapi_app.state.harness = harness or build_harness(active_settings)
        yield

    fastapi_app = FastAPI(
        title="BookBotLM AI Agent Harness",
        version="2.0.0",
        lifespan=lifespan,
    )

    # Allow TestClient without triggering lifespan if harness is pre-injected.
    if settings is not None:
        fastapi_app.state.settings = settings
    if harness is not None:
        fastapi_app.state.harness = harness

    @fastapi_app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @fastapi_app.get("/chat")
    async def chat_get(query: str, session_id: str = "api-default") -> dict[str, Any]:
        active_harness: AgentHarness = fastapi_app.state.harness
        result = await asyncio.to_thread(active_harness.run, query, session_id)
        return {
            "question": query,
            "response": result.answer,
            "citations": result.citations,
            "session_id": session_id,
            "trace_id": result.trace.trace_id,
        }

    @fastapi_app.post("/chat")
    async def chat_post(payload: ChatRequest) -> dict[str, Any]:
        active_harness: AgentHarness = fastapi_app.state.harness
        result = await asyncio.to_thread(
            active_harness.run, payload.query, payload.session_id
        )
        return {
            "question": payload.query,
            "response": result.answer,
            "citations": result.citations,
            "session_id": payload.session_id,
            "trace_id": result.trace.trace_id,
        }

    @fastapi_app.get("/sources")
    async def list_sources() -> dict[str, Any]:
        active_harness: AgentHarness = fastapi_app.state.harness
        sources = await asyncio.to_thread(active_harness.knowledge.list_sources)
        return {"sources": sources, "count": len(sources)}

    @fastapi_app.delete("/history/{session_id}")
    async def clear_history(session_id: str) -> dict[str, str]:
        active_harness: AgentHarness = fastapi_app.state.harness
        await asyncio.to_thread(active_harness.memory.clear_session, session_id)
        return {"status": "cleared", "session_id": session_id}

    @fastapi_app.post("/telegram")
    async def telegram_webhook(
        req: Request,
        background_tasks: BackgroundTasks,
        x_telegram_bot_api_secret_token: str | None = Header(default=None),
    ) -> dict[str, bool]:
        active_settings: Settings = fastapi_app.state.settings
        if not verify_telegram_secret(
            x_telegram_bot_api_secret_token,
            active_settings.telegram_webhook_secret,
        ):
            raise HTTPException(status_code=403, detail="Invalid Telegram webhook secret")

        data = await req.json()
        active_harness: AgentHarness = fastapi_app.state.harness

        update_id = data.get("update_id")
        if isinstance(update_id, int):
            is_new = active_harness.memory.mark_update_processed(update_id)
            if not is_new:
                return {"ok": True}

        background_tasks.add_task(
            handle_telegram_update,
            data,
            active_harness,
            active_settings.telegram_token,
        )
        return {"ok": True}

    return fastapi_app


app = create_app()
