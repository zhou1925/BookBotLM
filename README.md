# BookBotLM — AI Agent Harness Edition

**BookBotLM** (*Personal MiniNoteBookLM*) is a personal **AI Agent Harness + RAG** system inspired by NotebookLM, built with **FastAPI**, **Gemini (`google-genai`)**, **Qdrant**, and **Telegram**.

Instead of a fragile one-shot RAG script, the system wraps the LLM in a bounded **AI Agent Harness**:
- **Agent Execution Loop** (*Reason → Act → Observe*) with iteration, tool-call, and timeout budgets
- **Explicit Retrieval Tools** (`search_documents`, `get_page_context`, `list_sources`) for iterative search and page-level exploration
- **Session Memory & Compaction** stored in SQLite per `session_id` / Telegram `chat_id`
- **Guardrails & Grounding** (input sanitization, prompt-injection delimiters, sliding-window rate limits, score thresholds, and mandatory citations)
- **Observability & Offline Evals** via structured JSON execution traces and an evaluation script

---

## Architecture

```text
User (HTTP / Telegram)
        │
        ▼
┌───────────────────────────────────────────┐
│ FastAPI + Telegram Adapter (main.py)      │
│ - Secret header verification              │
│ - Update deduplication & BackgroundTasks  │
│ - 4096-char Telegram message chunking     │
└───────────────────┬───────────────────────┘
                    ▼
┌───────────────────────────────────────────┐
│ AI Agent Harness (app/harness.py)         │
│ - Input guardrails & rate limiting        │
│ - SQLite memory + rolling compaction      │
│ - Bounded Reason -> Act -> Observe loop   │
│ - Grounding check + citations             │
│ - Structured JSON trace logging           │
└───────┬───────────────────────┬───────────┘
        ▼                       ▼
┌───────────────────┐   ┌───────────────────┐
│ Gemini Provider   │   │ KnowledgeBase     │
│ (google-genai)    │   │ (Qdrant)          │
└───────────────────┘   └───────────────────┘
```

---

## Repository Structure

```text
.
├── app/
│   ├── config.py           # Environment config & validation
│   ├── clients.py          # google-genai & Qdrant client wrappers
│   ├── knowledge.py        # Collection setup, semantic search, page context, sources
│   ├── memory.py           # SQLite session memory + compaction + update dedup
│   ├── tools.py            # Harness tools exposed to the model
│   ├── guardrails.py       # Input checks, rate limiter, grounding & citations
│   ├── observability.py    # Structured JSON trace logger
│   ├── harness.py          # Core Agent Harness orchestrator
│   └── telegram.py         # Telegram webhook handler & commands
├── evals/
│   └── eval_harness.py     # Offline harness & grounding evaluation runner
├── tests/
│   ├── test_harness.py     # Unit & API integration tests
│   └── test_pipeline.py    # Ingestion & chunking tests
├── embedding_pipeline.py   # Offline PDF ingestion CLI (overlap + dedup + batches)
├── main.py                 # FastAPI entrypoint
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
└── .env.example
```

---

## Environment Variables

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Ingest PDF documents

Index a single PDF or an entire folder of PDFs (collection creation, page metadata, word overlap, and SHA-256 deduplication are automatic):

```bash
python embedding_pipeline.py --pdf path/to/book.pdf --source "Mi Libro"
# or ingest a directory:
python embedding_pipeline.py --dir ./books
```

### 3. Start the API & Telegram Bot

```bash
uvicorn main:app --reload
```

Endpoints:
- `GET /health` — Health check
- `GET /chat?query=...&session_id=api-default` — Query the Agent Harness
- `POST /chat` — JSON body `{"query": "...", "session_id": "..."}`
- `GET /sources` — List indexed books/documents
- `DELETE /history/{session_id}` — Clear conversation memory for a session
- `POST /telegram` — Telegram webhook (`/start`, `/help`, `/sources`, `/reset`)

---

## Testing & Evals

```bash
pip install -r requirements-dev.txt
pytest
python evals/eval_harness.py
```
