"""Telegram Bot webhook adapter with secret validation, commands, and message chunking."""

from __future__ import annotations

import hmac
import logging
from typing import Any

import httpx

from app.harness import AgentHarness

logger = logging.getLogger("bookbotlm.telegram")

TELEGRAM_MAX_LENGTH = 4096


def verify_telegram_secret(
    header_token: str | None,
    expected_secret: str,
) -> bool:
    """Validate X-Telegram-Bot-Api-Secret-Token when configured."""
    if not expected_secret:
        return True
    if not header_token:
        return False
    return hmac.compare_digest(header_token, expected_secret)


def split_telegram_message(
    text: str,
    max_len: int = TELEGRAM_MAX_LENGTH,
) -> list[str]:
    """Split long replies into chunks <= max_len on newline or space boundaries."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_len:
        return [cleaned]

    chunks: list[str] = []
    remaining = cleaned
    while remaining:
        if len(remaining) <= max_len:
            chunks.append(remaining)
            break

        split_at = remaining.rfind("\n", 0, max_len)
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, max_len)
        if split_at <= 0:
            split_at = max_len

        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()

    return [c for c in chunks if c]


def send_telegram_message(
    token: str,
    chat_id: int | str,
    text: str,
    timeout: float = 10.0,
) -> None:
    """Send one or more text chunks to a Telegram chat."""
    if not token:
        logger.warning("TELEGRAM_TOKEN not configured; skipping reply.")
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    for chunk in split_telegram_message(text):
        resp = httpx.post(
            url,
            json={"chat_id": chat_id, "text": chunk},
            timeout=timeout,
        )
        resp.raise_for_status()


def handle_telegram_update(
    data: dict[str, Any],
    harness: AgentHarness,
    telegram_token: str,
) -> None:
    """Process an incoming Telegram update in the background."""
    message = data.get("message") or data.get("edited_message")
    if not isinstance(message, dict):
        return

    chat = message.get("chat") or {}
    chat_id = chat.get("id")
    text = (message.get("text") or "").strip()
    if chat_id is None or not text:
        return

    session_id = f"tg:{chat_id}"

    try:
        reply = _dispatch_command_or_harness(text, session_id, harness)
        send_telegram_message(telegram_token, chat_id, reply)
    except Exception as exc:
        logger.exception("Error processing Telegram update for %s: %s", session_id, exc)
        try:
            send_telegram_message(
                telegram_token,
                chat_id,
                "Ocurrió un error temporal al procesar tu consulta. Intenta nuevamente.",
            )
        except Exception:
            pass


def _dispatch_command_or_harness(
    text: str,
    session_id: str,
    harness: AgentHarness,
) -> str:
    lowered = text.split()[0].lower()

    if lowered in ("/start", "/help"):
        return (
            "Hola, soy BookBotLM (con AI Agent Harness).\n"
            "Pregúntame sobre tus libros o documentos indexados.\n\n"
            "Comandos:\n"
            "/sources - Ver documentos indexados\n"
            "/reset - Reiniciar memoria de esta conversación"
        )

    if lowered == "/reset":
        harness.memory.clear_session(session_id)
        return "Memoria de esta conversación reiniciada."

    if lowered == "/sources":
        sources = harness.knowledge.list_sources()
        if not sources:
            return "No hay documentos indexados todavía."
        lines = [
            f"- {item['source']} ({item['chunks']} fragmentos, {item['pages_count']} págs.)"
            for item in sources
        ]
        return "Documentos indexados:\n" + "\n".join(lines)

    result = harness.run(text, session_id=session_id)
    return result.answer
