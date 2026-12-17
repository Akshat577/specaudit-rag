"""Main service facade orchestrating ingestion, retrieval, guardrails, generation, and tracing."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Literal

from qdrant_client import QdrantClient

from specaudit.config import Settings, get_settings
from specaudit.generation.generator import AnswerGenerator
from specaudit.guardrails.safety import evaluate_guardrails
from specaudit.ingestion.chunker import load_and_chunk_path
from specaudit.models import (
    IngestResponse,
    LatencyBreakdown,
    QueryRequest,
    QueryResponse,
)
from specaudit.observability.tracer import TraceLogger
from specaudit.retrieval.embeddings import build_embedders
from specaudit.retrieval.pipeline import SpecAuditRetriever
from specaudit.retrieval.reranker import build_reranker
from specaudit.retrieval.store import QdrantHybridStore


class SpecAuditService:
    """End-to-end SpecAudit RAG application service."""

    def __init__(
        self,
        settings: Settings | None = None,
        qdrant_client: QdrantClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        dense_embedder, sparse_embedder = build_embedders(
            provider=self.settings.embedding_provider,
            dense_model=self.settings.dense_model_name,
            openai_api_key=self.settings.openai_api_key,
        )
        reranker = build_reranker(
            provider=self.settings.reranker_provider,
            model_name=self.settings.reranker_model_name,
            cohere_api_key=self.settings.cohere_api_key,
        )
        self.store = QdrantHybridStore(
            collection_name=self.settings.qdrant_collection,
            dense_embedder=dense_embedder,
            sparse_embedder=sparse_embedder,
            qdrant_url=self.settings.qdrant_url,
            qdrant_api_key=self.settings.qdrant_api_key,
            qdrant_path=self.settings.qdrant_path,
            client=qdrant_client,
        )
        self.retriever = SpecAuditRetriever(
            store=self.store,
            reranker=reranker,
            top_k_dense=self.settings.top_k_dense,
            top_k_sparse=self.settings.top_k_sparse,
            top_k_fused=self.settings.top_k_fused,
        )
        self.generator = AnswerGenerator(
            provider=self.settings.llm_provider,
            model=self.settings.llm_model,
            gemini_api_key=self.settings.gemini_api_key,
            openai_api_key=self.settings.openai_api_key,
            ollama_base_url=self.settings.ollama_base_url,
        )
        self.tracer = TraceLogger(
            trace_log_path=self.settings.trace_log_path,
            langfuse_public_key=self.settings.langfuse_public_key,
            langfuse_secret_key=self.settings.langfuse_secret_key,
            langfuse_host=self.settings.langfuse_host,
        )

    def ingest_path(
        self,
        path: Path | None = None,
        recreate: bool = False,
        pdf_parser: Literal["pymupdf4llm", "pypdf"] | None = None,
    ) -> IngestResponse:
        """Ingest a file or directory into Qdrant."""
        target = path or Path(self.settings.corpus_dir)
        t0 = time.perf_counter()
        if recreate:
            self.store.ensure_collection(recreate=True)
        parser = pdf_parser or self.settings.pdf_parser
        chunks = load_and_chunk_path(target, pdf_parser=parser)
        indexed = self.store.upsert_chunks(chunks)
        doc_count = len({c.doc_id for c in chunks})
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return IngestResponse(
            documents_processed=doc_count,
            chunks_indexed=indexed,
            collection_name=self.settings.qdrant_collection,
            elapsed_ms=elapsed_ms,
        )

    def ensure_corpus_indexed(self) -> int:
        """Auto-index the default corpus if the Qdrant collection is empty."""
        count = self.store.count_points()
        if count == 0:
            corpus = Path(self.settings.corpus_dir)
            if corpus.exists():
                resp = self.ingest_path(corpus, recreate=False)
                return resp.chunks_indexed
        return count

    def query(self, request: QueryRequest, record_trace: bool = True) -> QueryResponse:
        """Execute full Retrieve -> Rerank -> Guardrail -> Generate -> Trace pipeline."""
        total_start = time.perf_counter()
        trace_id = uuid.uuid4().hex[:16]
        threshold = (
            request.score_threshold
            if request.score_threshold is not None
            else self.settings.rerank_score_threshold
        )

        ret_out = self.retriever.retrieve(
            query=request.query,
            mode=request.mode,
            top_k=request.top_k,
            use_query_expansion=request.use_query_expansion,
        )
        decision = evaluate_guardrails(
            query=request.query,
            chunks=ret_out.chunks,
            mode=request.mode,
            score_threshold=threshold,
            enable_guardrail=request.enable_guardrail,
        )

        t_gen = time.perf_counter()
        if decision.should_abstain:
            answer_text = (
                "I cannot find sufficient evidence in the indexed specifications to answer this. "
                f"Reason: {decision.reason}"
            )
            citations = []
            provider_used = self.settings.llm_provider
        else:
            generated = self.generator.generate(request.query, decision.sanitized_chunks)
            answer_text = generated.answer
            citations = generated.citations
            provider_used = generated.provider_used
        gen_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)
        total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)

        response = QueryResponse(
            query=request.query,
            mode=request.mode,
            answer=answer_text,
            abstained=decision.should_abstain,
            abstention_reason=decision.reason,
            confidence=decision.confidence,
            rewritten_queries=ret_out.rewritten_queries,
            citations=citations,
            retrieved_chunks=decision.sanitized_chunks,
            latency=LatencyBreakdown(
                query_rewrite_ms=ret_out.query_rewrite_ms,
                retrieval_ms=ret_out.retrieval_ms,
                rerank_ms=ret_out.rerank_ms,
                generation_ms=gen_ms,
                total_ms=total_ms,
            ),
            trace_id=trace_id,
            llm_provider=provider_used,
        )
        if record_trace:
            self.tracer.record(response, flagged_injections=decision.flagged_injections)
        return response
