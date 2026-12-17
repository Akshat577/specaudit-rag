"""Dense and sparse embedding providers for hybrid Qdrant retrieval."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Protocol

import httpx
from qdrant_client import models

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_.][a-zA-Z0-9]+)*")


class DenseEmbedder(Protocol):
    """Protocol for dense vector embedding providers."""

    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class SparseEmbedder(Protocol):
    """Protocol for sparse vector embedding providers."""

    def embed_documents(self, texts: list[str]) -> list[models.SparseVector]: ...

    def embed_query(self, query: str) -> models.SparseVector: ...


class FastEmbedDenseProvider:
    """Local ONNX dense embeddings via FastEmbed (default: BAAI/bge-small-en-v1.5)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)
        meta = next(
            (m for m in TextEmbedding.list_supported_models() if m["model"] == model_name),
            None,
        )
        self.dimension = int(meta["dim"]) if meta and "dim" in meta else len(self.embed_query("test"))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._model.embed(texts)]

    def embed_query(self, query: str) -> list[float]:
        return next(iter(self._model.query_embed(query))).tolist()


class OpenAIDenseProvider:
    """OpenAI embeddings via REST API."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "text-embedding-3-small",
        dimension: int = 1536,
    ) -> None:
        self._api_key = api_key
        self._model_name = model_name
        self.dimension = dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        resp = httpx.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={"model": self._model_name, "input": texts},
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        return [item["embedding"] for item in sorted(data, key=lambda x: x["index"])]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_documents([query])[0]


class HashDenseProvider:
    """Deterministic lightweight dense embedder for fast offline unit tests."""

    def __init__(self, dimension: int = 128) -> None:
        self.dimension = dimension

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = TOKEN_RE.findall(text.lower())
        for tok in tokens:
            h = int(hashlib.blake2b(tok.encode(), digest_size=8).hexdigest(), 16)
            idx = h % self.dimension
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


class FastEmbedBM25Provider:
    """Local BM25 sparse vector encoder via FastEmbed ('Qdrant/bm25')."""

    def __init__(self, model_name: str = "Qdrant/bm25") -> None:
        from fastembed import SparseTextEmbedding

        self._model = SparseTextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[models.SparseVector]:
        return [
            models.SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist())
            for sv in self._model.embed(texts)
        ]

    def embed_query(self, query: str) -> models.SparseVector:
        sv = next(iter(self._model.query_embed(query)))
        return models.SparseVector(indices=sv.indices.tolist(), values=sv.values.tolist())


class TokenSparseProvider:
    """Deterministic hashed-token sparse embedder (sublinear TF) for offline tests."""

    MODULO = 262_144

    @classmethod
    def _tokenize(cls, text: str) -> list[str]:
        raw = TOKEN_RE.findall(text.lower())
        tokens: list[str] = []
        for tok in raw:
            tokens.append(tok)
            if "-" in tok or "_" in tok:
                tokens.extend(part for part in re.split(r"[-_]", tok) if part)
        return tokens

    @classmethod
    def _encode(cls, text: str) -> models.SparseVector:
        counts = Counter(cls._tokenize(text))
        bucket_weights: dict[int, float] = {}
        for tok, freq in counts.items():
            idx = int(hashlib.blake2b(tok.encode(), digest_size=4).hexdigest(), 16) % cls.MODULO
            weight = 1.0 + math.log(freq)
            bucket_weights[idx] = bucket_weights.get(idx, 0.0) + weight
        sorted_items = sorted(bucket_weights.items())
        return models.SparseVector(
            indices=[k for k, _ in sorted_items],
            values=[v for _, v in sorted_items],
        )

    def embed_documents(self, texts: list[str]) -> list[models.SparseVector]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> models.SparseVector:
        return self._encode(query)


def build_embedders(
    provider: str,
    dense_model: str,
    openai_api_key: str | None = None,
) -> tuple[DenseEmbedder, SparseEmbedder]:
    """Instantiate paired dense and sparse embedders from configuration."""
    if provider == "hash":
        return HashDenseProvider(), TokenSparseProvider()
    if provider == "openai":
        if not openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai")
        return OpenAIDenseProvider(api_key=openai_api_key), FastEmbedBM25Provider()
    return FastEmbedDenseProvider(model_name=dense_model), FastEmbedBM25Provider()
