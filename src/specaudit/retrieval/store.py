"""Qdrant vector store supporting Dense, Sparse (BM25), and Native RRF Hybrid Search."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from qdrant_client import QdrantClient, models

from specaudit.models import DocumentChunk, RetrievedChunk
from specaudit.retrieval.embeddings import DenseEmbedder, SparseEmbedder

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


def _point_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class QdrantHybridStore:
    """Manages indexing and multi-mode retrieval in Qdrant."""

    def __init__(
        self,
        collection_name: str,
        dense_embedder: DenseEmbedder,
        sparse_embedder: SparseEmbedder,
        qdrant_url: str | None = None,
        qdrant_api_key: str | None = None,
        qdrant_path: str | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.dense_embedder = dense_embedder
        self.sparse_embedder = sparse_embedder

        if client is not None:
            self.client = client
        elif qdrant_url:
            self.client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        elif qdrant_path == ":memory:":
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(path=qdrant_path or "./data/qdrant_db")

    def ensure_collection(self, recreate: bool = False) -> None:
        """Create the hybrid collection (dense + IDF-weighted sparse) if absent."""
        exists = self.client.collection_exists(self.collection_name)
        if exists and recreate:
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=self.dense_embedder.dimension,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )

    def count_points(self) -> int:
        """Return total indexed chunks in Qdrant."""
        if not self.client.collection_exists(self.collection_name):
            return 0
        return int(self.client.count(collection_name=self.collection_name, exact=True).count)

    def upsert_chunks(self, chunks: Sequence[DocumentChunk], batch_size: int = 32) -> int:
        """Encode dense + sparse vectors and upsert chunks idempotently into Qdrant."""
        if not chunks:
            return 0
        self.ensure_collection(recreate=False)

        total = 0
        for start in range(0, len(chunks), batch_size):
            batch = list(chunks[start : start + batch_size])
            texts = [c.content for c in batch]
            dense_vecs = self.dense_embedder.embed_documents(texts)
            sparse_vecs = self.sparse_embedder.embed_documents(texts)

            points = [
                models.PointStruct(
                    id=_point_uuid(chunk.chunk_id),
                    vector={
                        DENSE_VECTOR_NAME: d_vec,
                        SPARSE_VECTOR_NAME: s_vec,
                    },
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "doc_title": chunk.doc_title,
                        "source_path": chunk.source_path,
                        "section": chunk.section,
                        "parent_context": chunk.parent_context,
                        "page": chunk.page,
                        "chunk_index": chunk.chunk_index,
                        "content": chunk.content,
                        "part_numbers": chunk.part_numbers,
                        "has_table": chunk.has_table,
                    },
                )
                for chunk, d_vec, s_vec in zip(batch, dense_vecs, sparse_vecs, strict=True)
            ]
            self.client.upsert(collection_name=self.collection_name, points=points)
            total += len(points)
        return total

    @staticmethod
    def _to_retrieved(
        point: models.ScoredPoint,
        rank: int,
        score_field: str,
    ) -> RetrievedChunk:
        payload = point.payload or {}
        score_val = float(point.score)
        kwargs = {
            "dense_score": score_val if score_field == "dense" else None,
            "sparse_score": score_val if score_field == "sparse" else None,
            "rrf_score": score_val if score_field == "rrf" else None,
        }
        return RetrievedChunk(
            chunk_id=str(payload.get("chunk_id", point.id)),
            doc_id=str(payload.get("doc_id", "")),
            doc_title=str(payload.get("doc_title", "")),
            section=str(payload.get("section", "")),
            parent_context=str(payload.get("parent_context", "")),
            page=int(payload.get("page", 1)),
            content=str(payload.get("content", "")),
            part_numbers=list(payload.get("part_numbers", [])),
            has_table=bool(payload.get("has_table", False)),
            final_score=score_val,
            rank=rank,
            **kwargs,
        )

    def search_dense(self, query: str, limit: int = 10) -> list[RetrievedChunk]:
        """Pure dense cosine similarity search."""
        if self.count_points() == 0:
            return []
        q_vec = self.dense_embedder.embed_query(query)
        result = self.client.query_points(
            collection_name=self.collection_name,
            query=q_vec,
            using=DENSE_VECTOR_NAME,
            limit=limit,
            with_payload=True,
        )
        return [
            self._to_retrieved(pt, idx, "dense")
            for idx, pt in enumerate(result.points, start=1)
        ]

    def search_sparse(self, query: str, limit: int = 10) -> list[RetrievedChunk]:
        """Pure sparse BM25/IDF search."""
        if self.count_points() == 0:
            return []
        q_sparse = self.sparse_embedder.embed_query(query)
        result = self.client.query_points(
            collection_name=self.collection_name,
            query=q_sparse,
            using=SPARSE_VECTOR_NAME,
            limit=limit,
            with_payload=True,
        )
        return [
            self._to_retrieved(pt, idx, "sparse")
            for idx, pt in enumerate(result.points, start=1)
        ]

    def search_hybrid_rrf(
        self,
        queries: list[str],
        top_k_dense: int = 20,
        top_k_sparse: int = 20,
        limit: int = 20,
    ) -> list[RetrievedChunk]:
        """Hybrid retrieval combining dense and sparse prefetches via Qdrant native RRF."""
        if self.count_points() == 0 or not queries:
            return []

        prefetches: list[models.Prefetch] = []
        for q in queries:
            d_vec = self.dense_embedder.embed_query(q)
            s_vec = self.sparse_embedder.embed_query(q)
            prefetches.append(
                models.Prefetch(query=d_vec, using=DENSE_VECTOR_NAME, limit=top_k_dense)
            )
            prefetches.append(
                models.Prefetch(query=s_vec, using=SPARSE_VECTOR_NAME, limit=top_k_sparse)
            )

        result = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetches,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return [
            self._to_retrieved(pt, idx, "rrf")
            for idx, pt in enumerate(result.points, start=1)
        ]
