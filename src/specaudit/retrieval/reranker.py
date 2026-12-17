"""Cross-encoder and API reranking providers."""

from __future__ import annotations

import re
from typing import Protocol

import httpx


class Reranker(Protocol):
    """Protocol for second-stage passage rerankers."""

    def score(self, query: str, documents: list[str]) -> list[float]: ...


class FastEmbedCrossEncoderReranker:
    """Local ONNX Cross-Encoder reranker (default: Xenova/ms-marco-MiniLM-L-6-v2)."""

    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model_name)

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        return [float(s) for s in self._model.rerank(query=query, documents=documents)]


class CohereReranker:
    """Cohere Rerank v2 REST API provider."""

    def __init__(self, api_key: str, model_name: str = "rerank-v3.5") -> None:
        self._api_key = api_key
        self._model_name = model_name

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        resp = httpx.post(
            "https://api.cohere.com/v2/rerank",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={
                "model": self._model_name,
                "query": query,
                "documents": documents,
                "top_n": len(documents),
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        results = resp.json()["results"]
        scores = [0.0] * len(documents)
        for item in results:
            # Map [0, 1] Cohere relevance score onto a logit-like range compatible with threshold
            scores[item["index"]] = float(item["relevance_score"]) * 10.0 - 5.0
        return scores


class LexicalOverlapReranker:
    """Fast deterministic reranker for unit tests (exact token & phrase overlap)."""

    _TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_.][a-zA-Z0-9]+)*")

    def score(self, query: str, documents: list[str]) -> list[float]:
        q_tokens = set(self._TOKEN_RE.findall(query.lower()))
        if not q_tokens:
            return [-5.0 for _ in documents]
        scores: list[float] = []
        for doc in documents:
            d_tokens = set(self._TOKEN_RE.findall(doc.lower()))
            overlap = len(q_tokens & d_tokens) / len(q_tokens)
            # Map overlap [0, 1] into [-6.0, +4.0] so threshold=-2.5 behaves consistently
            scores.append(overlap * 10.0 - 6.0)
        return scores


def build_reranker(
    provider: str,
    model_name: str,
    cohere_api_key: str | None = None,
) -> Reranker:
    """Instantiate configured reranker provider."""
    if provider == "lexical":
        return LexicalOverlapReranker()
    if provider == "cohere":
        if not cohere_api_key:
            raise ValueError("COHERE_API_KEY is required when RERANKER_PROVIDER=cohere")
        return CohereReranker(api_key=cohere_api_key)
    return FastEmbedCrossEncoderReranker(model_name=model_name)
