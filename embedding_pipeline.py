"""Offline document ingestion pipeline for BookBotLM AI Agent Harness."""

from __future__ import annotations

import argparse
import hashlib
import uuid
from pathlib import Path

import pymupdf
from qdrant_client.models import PointStruct

from app.clients import GeminiProvider, create_qdrant_client
from app.config import Settings, get_settings
from app.knowledge import KnowledgeBase


def split_text(
    text: str,
    max_words: int = 400,
    overlap_words: int = 60,
) -> list[str]:
    """Split text into word-bounded chunks with configurable overlap."""
    words = (text or "").split()
    if not words:
        return []

    if max_words <= 0:
        raise ValueError("max_words must be positive")

    safe_overlap = max(0, min(overlap_words, max_words - 1))
    step = max(1, max_words - safe_overlap)

    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + max_words]
        chunks.append(" ".join(window))
        if start + max_words >= len(words):
            break
    return chunks


def extract_pages_from_pdf(pdf_path: str | Path) -> list[tuple[int, str]]:
    """Extract (1-based page number, text) tuples from a PDF using PyMuPDF."""
    pages: list[tuple[int, str]] = []
    with pymupdf.open(str(pdf_path)) as doc:
        for idx, page in enumerate(doc, start=1):
            content = (page.get_text() or "").strip()
            if content:
                pages.append((idx, content))
    return pages


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """Extract concatenated raw text from a PDF file."""
    return "\n\n".join(text for _, text in extract_pages_from_pdf(pdf_path))


def compute_doc_hash(pages: list[tuple[int, str]]) -> str:
    """Compute deterministic SHA-256 hash over extracted document pages."""
    hasher = hashlib.sha256()
    for page_num, text in pages:
        hasher.update(f"p{page_num}:".encode("utf-8"))
        hasher.update(text.encode("utf-8"))
    return hasher.hexdigest()


def add_text_pages(
    knowledge: KnowledgeBase,
    source_name: str,
    pages: list[tuple[int, str]],
    max_words: int = 400,
    overlap_words: int = 60,
    force: bool = False,
) -> int:
    """Chunk, embed, and upsert page-aware vectors into Qdrant idempotently."""
    if not pages:
        return 0

    doc_hash = compute_doc_hash(pages)
    if not force and knowledge.has_doc_hash(doc_hash):
        print(f"⏭️  Source '{source_name}' already indexed (hash={doc_hash[:10]}). Skipping.")
        return 0

    points: list[PointStruct] = []
    chunk_counter = 0

    for page_num, page_text in pages:
        fragments = split_text(
            page_text, max_words=max_words, overlap_words=overlap_words
        )
        for fragment in fragments:
            embedding = knowledge.embed_fn(fragment, "RETRIEVAL_DOCUMENT")
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=embedding,
                    payload={
                        "text": fragment,
                        "source": source_name,
                        "page": page_num,
                        "chunk_index": chunk_counter,
                        "doc_hash": doc_hash,
                    },
                )
            )
            chunk_counter += 1

    if not points:
        return 0

    inserted = knowledge.upsert_points(points)
    print(f"✅ Source '{source_name}' indexed ({inserted} chunks across {len(pages)} pages)")
    return inserted


def add_text_source(
    knowledge: KnowledgeBase,
    source_name: str,
    full_text: str,
    max_words: int = 400,
    overlap_words: int = 60,
    force: bool = False,
) -> int:
    """Ingest a plain text document as a single-page source."""
    cleaned = (full_text or "").strip()
    if not cleaned:
        return 0
    return add_text_pages(
        knowledge=knowledge,
        source_name=source_name,
        pages=[(1, cleaned)],
        max_words=max_words,
        overlap_words=overlap_words,
        force=force,
    )


def build_knowledge_base(settings: Settings | None = None) -> KnowledgeBase:
    """Initialize settings, Gemini embedder, and Qdrant KnowledgeBase."""
    cfg = settings or get_settings()
    cfg.validate_core(require_telegram=False)
    llm = GeminiProvider(cfg)
    qdrant = create_qdrant_client(cfg)
    return KnowledgeBase(
        qdrant=qdrant,
        embed_fn=llm.embed,
        collection_name=cfg.collection_name,
        vector_size=cfg.embedding_dimensions,
    )


def ingest_pdf(
    pdf_path: str | Path,
    knowledge: KnowledgeBase,
    source_name: str | None = None,
    max_words: int = 400,
    overlap_words: int = 60,
    force: bool = False,
) -> int:
    """Extract and ingest a single PDF file into the knowledge base."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    label = source_name or path.stem
    pages = extract_pages_from_pdf(path)
    return add_text_pages(
        knowledge=knowledge,
        source_name=label,
        pages=pages,
        max_words=max_words,
        overlap_words=overlap_words,
        force=force,
    )


def main() -> None:
    """CLI entrypoint for ingesting one PDF or a directory of PDFs."""
    parser = argparse.ArgumentParser(
        description="Ingest PDF books/documents into BookBotLM Qdrant collection."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pdf", help="Path to a single PDF file.")
    group.add_argument("--dir", help="Directory containing PDF files.")
    parser.add_argument("--source", help="Custom source name (for --pdf).")
    parser.add_argument("--max-words", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=60)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-index even if the document hash already exists.",
    )
    args = parser.parse_args()

    knowledge = build_knowledge_base()

    if args.pdf:
        ingest_pdf(
            args.pdf,
            knowledge=knowledge,
            source_name=args.source,
            max_words=args.max_words,
            overlap_words=args.overlap,
            force=args.force,
        )
    else:
        pdf_dir = Path(args.dir)
        if not pdf_dir.is_dir():
            raise NotADirectoryError(f"Directory not found: {pdf_dir}")
        pdfs = sorted(pdf_dir.glob("*.pdf"))
        if not pdfs:
            print(f"No PDF files found in {pdf_dir}")
            return
        for pdf in pdfs:
            ingest_pdf(
                pdf,
                knowledge=knowledge,
                max_words=args.max_words,
                overlap_words=args.overlap,
                force=args.force,
            )

    print("✅ Embedding pipeline completed successfully!")


if __name__ == "__main__":
    main()
