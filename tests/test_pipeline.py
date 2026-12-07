"""Tests for chunking, collection auto-creation, and idempotent ingestion."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf
from qdrant_client import QdrantClient

from app.knowledge import KnowledgeBase
from embedding_pipeline import (
    add_text_pages,
    extract_pages_from_pdf,
    ingest_pdf,
    split_text,
)


def _dummy_embed(text: str, _task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
    return [float(len(text) % 7 + 1), 0.5, 0.25, 0.1]


class IngestionPipelineTests(unittest.TestCase):
    def test_split_text_with_overlap(self) -> None:
        words = " ".join(f"w{i}" for i in range(10))
        chunks = split_text(words, max_words=4, overlap_words=1)
        self.assertEqual(
            chunks,
            [
                "w0 w1 w2 w3",
                "w3 w4 w5 w6",
                "w6 w7 w8 w9",
            ],
        )
        self.assertEqual(split_text(""), [])

    def test_idempotent_hash_deduplication(self) -> None:
        qdrant = QdrantClient(":memory:")
        kb = KnowledgeBase(
            qdrant=qdrant,
            embed_fn=_dummy_embed,
            collection_name="ingest_test",
            vector_size=4,
        )

        pages = [(1, "Contenido del capítulo uno."), (2, "Contenido del capítulo dos.")]
        first = add_text_pages(kb, "LibroTest", pages)
        second = add_text_pages(kb, "LibroTest", pages)
        forced = add_text_pages(kb, "LibroTest", pages, force=True)

        self.assertEqual(first, 2)
        self.assertEqual(second, 0)
        self.assertEqual(forced, 2)

    def test_pdf_extraction_and_ingestion(self) -> None:
        qdrant = QdrantClient(":memory:")
        kb = KnowledgeBase(
            qdrant=qdrant,
            embed_fn=_dummy_embed,
            collection_name="pdf_test",
            vector_size=4,
        )

        with TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "sample.pdf"
            with pymupdf.open() as doc:
                p1 = doc.new_page()
                p1.insert_text((72, 72), "Primera pagina sobre Python y RAG.")
                p2 = doc.new_page()
                p2.insert_text((72, 72), "Segunda pagina sobre Qdrant y Harness.")
                doc.save(str(pdf_path))

            pages = extract_pages_from_pdf(pdf_path)
            self.assertEqual(len(pages), 2)
            self.assertEqual(pages[0][0], 1)
            self.assertIn("Python", pages[0][1])

            inserted = ingest_pdf(pdf_path, knowledge=kb)
            self.assertEqual(inserted, 2)
            sources = kb.list_sources()
            self.assertEqual(sources[0]["source"], "sample")
            self.assertEqual(sources[0]["pages_count"], 2)


if __name__ == "__main__":
    unittest.main()
