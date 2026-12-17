"""Multi-stage retrieval pipeline: Query Expansion -> Hybrid RRF -> Cross-Encoder Rerank."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from specaudit.models import RetrievalMode, RetrievedChunk
from specaudit.retrieval.reranker import Reranker
from specaudit.retrieval.store import QdrantHybridStore


def expand_technical_query(query: str) -> list[str]:
    """Generate deterministic technical query expansions for acronyms and specs."""
    variants = [query]
    replacements = {
        "r_ds(on)": "on-resistance drain-source R_DS(on)",
        "rds(on)": "on-resistance drain-source R_DS(on)",
        "v_gs": "gate-source voltage V_GS",
        "vgs": "gate-source voltage V_GS",
        "r_th": "thermal resistance junction-to-case R_th",
        "ccd": "critical current density CCD lithium dendrite",
        "blt": "bond-line thickness BLT thermal impedance",
        "ftti": "fault tolerant time interval FTTI safe state",
        "hvil": "high-voltage interlock loop HVIL",
        "soc": "state of charge SOC Kalman",
        "emc": "CISPR 25 conducted radiated emissions EMC",
    }
    lower_q = query.lower()
    extra_terms: list[str] = []
    for key, expansion in replacements.items():
        if re.search(rf"\b{re.escape(key)}\b", lower_q):
            extra_terms.append(expansion)
    if extra_terms:
        variants.append(f"{query} {' '.join(extra_terms)}")
    return variants


@dataclass
class RetrievalOutput:
    """Intermediate output returned by SpecAuditRetriever."""

    chunks: list[RetrievedChunk]
    rewritten_queries: list[str]
    query_rewrite_ms: float
    retrieval_ms: float
    rerank_ms: float


class SpecAuditRetriever:
    """Executes selectable retrieval stages for ablation testing and production queries."""

    def __init__(
        self,
        store: QdrantHybridStore,
        reranker: Reranker,
        top_k_dense: int = 20,
        top_k_sparse: int = 20,
        top_k_fused: int = 20,
    ) -> None:
        self.store = store
        self.reranker = reranker
        self.top_k_dense = top_k_dense
        self.top_k_sparse = top_k_sparse
        self.top_k_fused = top_k_fused

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
        top_k: int = 5,
        use_query_expansion: bool = False,
    ) -> RetrievalOutput:
        """Run the requested retrieval mode and return ranked chunks with latency timings."""
        t0 = time.perf_counter()
        queries = expand_technical_query(query) if use_query_expansion else [query]
        query_rewrite_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        if mode == RetrievalMode.DENSE:
            candidates = self.store.search_dense(query=queries[0], limit=top_k)
            retrieval_ms = (time.perf_counter() - t1) * 1000.0
            return RetrievalOutput(
                chunks=candidates,
                rewritten_queries=queries,
                query_rewrite_ms=round(query_rewrite_ms, 2),
                retrieval_ms=round(retrieval_ms, 2),
                rerank_ms=0.0,
            )

        if mode == RetrievalMode.SPARSE:
            candidates = self.store.search_sparse(query=queries[0], limit=top_k)
            retrieval_ms = (time.perf_counter() - t1) * 1000.0
            return RetrievalOutput(
                chunks=candidates,
                rewritten_queries=queries,
                query_rewrite_ms=round(query_rewrite_ms, 2),
                retrieval_ms=round(retrieval_ms, 2),
                rerank_ms=0.0,
            )

        fused_limit = top_k if mode == RetrievalMode.HYBRID else max(self.top_k_fused, top_k * 3)
        candidates = self.store.search_hybrid_rrf(
            queries=queries,
            top_k_dense=self.top_k_dense,
            top_k_sparse=self.top_k_sparse,
            limit=fused_limit,
        )
        retrieval_ms = (time.perf_counter() - t1) * 1000.0

        if mode == RetrievalMode.HYBRID or not candidates:
            return RetrievalOutput(
                chunks=candidates[:top_k],
                rewritten_queries=queries,
                query_rewrite_ms=round(query_rewrite_ms, 2),
                retrieval_ms=round(retrieval_ms, 2),
                rerank_ms=0.0,
            )

        # Second-stage Cross-Encoder Reranking
        t2 = time.perf_counter()
        rerank_scores = self.reranker.score(query=query, documents=[c.content for c in candidates])
        reranked: list[RetrievedChunk] = []
        for chunk, r_score in zip(candidates, rerank_scores, strict=True):
            updated = chunk.model_copy(
                update={
                    "rerank_score": round(float(r_score), 4),
                    "final_score": round(float(r_score), 4),
                }
            )
            reranked.append(updated)

        reranked.sort(key=lambda c: c.final_score, reverse=True)
        final_chunks = [
            c.model_copy(update={"rank": idx})
            for idx, c in enumerate(reranked[:top_k], start=1)
        ]
        rerank_ms = (time.perf_counter() - t2) * 1000.0

        return RetrievalOutput(
            chunks=final_chunks,
            rewritten_queries=queries,
            query_rewrite_ms=round(query_rewrite_ms, 2),
            retrieval_ms=round(retrieval_ms, 2),
            rerank_ms=round(rerank_ms, 2),
        )
