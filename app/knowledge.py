"""Vector knowledge base operations backed by Qdrant."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

from qdrant_client import QdrantClient, models

from app.guardrails import sanitize_retrieved_text


class KnowledgeBase:
    """Manages Qdrant collection lifecycle, indexing, and retrieval."""

    def __init__(
        self,
        qdrant: QdrantClient,
        embed_fn: Callable[[str, str], list[float]],
        collection_name: str = "chat_collection",
        vector_size: int = 768,
    ) -> None:
        self.qdrant = qdrant
        self.embed_fn = embed_fn
        self.collection_name = collection_name
        self.vector_size = vector_size

    def ensure_collection(self) -> None:
        """Create the Qdrant collection and payload indexes if they do not exist."""
        if not self.qdrant.collection_exists(self.collection_name):
            self.qdrant.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

        for field_name, schema in (
            ("source", models.PayloadSchemaType.KEYWORD),
            ("doc_hash", models.PayloadSchemaType.KEYWORD),
            ("page", models.PayloadSchemaType.INTEGER),
        ):
            try:
                self.qdrant.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=schema,
                )
            except Exception:
                # In-memory Qdrant or already-indexed fields may ignore/reject index calls.
                pass

    def has_doc_hash(self, doc_hash: str) -> bool:
        """Return True if a document with this hash is already indexed."""
        if not self.qdrant.collection_exists(self.collection_name):
            return False

        points, _ = self.qdrant.scroll(
            collection_name=self.collection_name,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_hash",
                        match=models.MatchValue(value=doc_hash),
                    )
                ]
            ),
            limit=1,
            with_payload=False,
            with_vectors=False,
        )
        return len(points) > 0

    def upsert_points(
        self,
        points: list[models.PointStruct],
        batch_size: int = 50,
    ) -> int:
        """Upsert vector points in bounded batches."""
        self.ensure_collection()
        total = 0
        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            self.qdrant.upsert(collection_name=self.collection_name, points=batch)
            total += len(batch)
        return total

    def search_documents(
        self,
        query: str,
        source: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Semantic search over indexed book chunks."""
        if not self.qdrant.collection_exists(self.collection_name):
            return []

        bounded_limit = max(1, min(int(limit), 10))
        query_vector = self.embed_fn(query, "RETRIEVAL_QUERY")

        query_filter = None
        if source:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="source",
                        match=models.MatchValue(value=source),
                    )
                ]
            )

        result = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            with_payload=True,
            limit=bounded_limit,
        )

        hits: list[dict[str, Any]] = []
        for point in result.points:
            payload = point.payload or {}
            hits.append(
                {
                    "source": payload.get("source", "desconocido"),
                    "page": payload.get("page"),
                    "chunk_index": payload.get("chunk_index"),
                    "score": round(float(getattr(point, "score", 0.0) or 0.0), 4),
                    "text": sanitize_retrieved_text(str(payload.get("text", ""))),
                }
            )
        return hits

    def get_page_context(
        self,
        source: str,
        page: int,
        window: int = 1,
    ) -> list[dict[str, Any]]:
        """Fetch sequential chunks around a specific book page."""
        if not self.qdrant.collection_exists(self.collection_name):
            return []

        bounded_window = max(0, min(int(window), 3))
        min_page = max(1, int(page) - bounded_window)
        max_page = int(page) + bounded_window

        points, _ = self.qdrant.scroll(
            collection_name=self.collection_name,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="source",
                        match=models.MatchValue(value=source),
                    ),
                    models.FieldCondition(
                        key="page",
                        range=models.Range(gte=min_page, lte=max_page),
                    ),
                ]
            ),
            limit=20,
            with_payload=True,
            with_vectors=False,
        )

        chunks: list[dict[str, Any]] = []
        for point in points:
            payload = point.payload or {}
            chunks.append(
                {
                    "source": payload.get("source", source),
                    "page": payload.get("page"),
                    "chunk_index": payload.get("chunk_index", 0),
                    "score": 1.0,
                    "text": sanitize_retrieved_text(str(payload.get("text", ""))),
                }
            )

        chunks.sort(
            key=lambda item: (
                int(item["page"] or 0),
                int(item["chunk_index"] or 0),
            )
        )
        return chunks

    def list_sources(self, max_scan: int = 2000) -> list[dict[str, Any]]:
        """List indexed sources with chunk counts and page coverage."""
        if not self.qdrant.collection_exists(self.collection_name):
            return []

        points, _ = self.qdrant.scroll(
            collection_name=self.collection_name,
            limit=max_scan,
            with_payload=["source", "page"],
            with_vectors=False,
        )

        grouped: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"chunks": 0, "pages": set()}
        )
        for point in points:
            payload = point.payload or {}
            src = str(payload.get("source") or "desconocido")
            grouped[src]["chunks"] += 1
            if payload.get("page") is not None:
                grouped[src]["pages"].add(int(payload["page"]))

        sources: list[dict[str, Any]] = []
        for name in sorted(grouped):
            pages = grouped[name]["pages"]
            sources.append(
                {
                    "source": name,
                    "chunks": grouped[name]["chunks"],
                    "pages_count": len(pages),
                }
            )
        return sources
