"""Core Pydantic data models for SpecAudit RAG."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class RetrievalMode(StrEnum):
    """Supported retrieval pipeline variants for ablation and querying."""

    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class DocumentChunk(BaseModel):
    """A single indexed chunk with structural and domain metadata."""

    chunk_id: str
    doc_id: str
    doc_title: str
    source_path: str
    section: str
    parent_context: str = ""
    page: int = 1
    chunk_index: int = 0
    content: str
    part_numbers: list[str] = Field(default_factory=list)
    has_table: bool = False
    token_estimate: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """A retrieved chunk with multi-stage scoring telemetry."""

    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    parent_context: str = ""
    page: int = 1
    content: str
    part_numbers: list[str] = Field(default_factory=list)
    has_table: bool = False
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    final_score: float = 0.0
    rank: int = 1


class Citation(BaseModel):
    """Grounded citation linking a generated claim to an exact source chunk."""

    chunk_id: str
    doc_title: str
    section: str
    page: int
    snippet: str
    score: float


class LatencyBreakdown(BaseModel):
    """Per-stage latency timings in milliseconds."""

    query_rewrite_ms: float = 0.0
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0


class QueryRequest(BaseModel):
    """API request payload for querying the RAG pipeline."""

    query: str = Field(..., min_length=2, max_length=2000)
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    top_k: int = Field(default=5, ge=1, le=20)
    use_query_expansion: bool = False
    enable_guardrail: bool = True
    score_threshold: float | None = None


class QueryResponse(BaseModel):
    """Structured, grounded RAG response with citations and observability telemetry."""

    query: str
    mode: RetrievalMode
    answer: str
    abstained: bool = False
    abstention_reason: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    rewritten_queries: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    latency: LatencyBreakdown
    trace_id: str
    llm_provider: str


class IngestResponse(BaseModel):
    """Response returned after ingesting documents into Qdrant."""

    documents_processed: int
    chunks_indexed: int
    collection_name: str
    elapsed_ms: float


class EvalCase(BaseModel):
    """Single ground-truth evaluation test case."""

    id: str
    query: str
    category: str  # exact_part_lookup | table_extraction | conceptual | multi_constraint | unanswerable
    expected_doc_ids: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)
    reference_answer: str = ""
    should_abstain: bool = False


class EvalCaseResult(BaseModel):
    """Evaluation outcome for a single query under a specific retrieval mode."""

    case_id: str
    category: str
    should_abstain: bool
    abstained: bool
    hit_at_k: bool
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    keyword_coverage: float
    faithfulness_proxy: float
    latency_ms: float
    top_rerank_score: float | None = None


class ModeBenchmarkSummary(BaseModel):
    """Aggregated IR & RAG quality metrics for one retrieval mode."""

    mode: RetrievalMode
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    hit_rate_at_k: float
    mean_recall_at_k: float
    mrr_at_k: float
    ndcg_at_k: float
    keyword_coverage: float
    faithfulness_score: float
    abstention_accuracy: float
    p50_latency_ms: float
    p95_latency_ms: float


class BenchmarkReport(BaseModel):
    """Complete ablation benchmark report across all tested retrieval modes."""

    generated_at: str
    top_k: int
    score_threshold: float
    summaries: list[ModeBenchmarkSummary]
    gate_passed: bool
    gate_checks: list[str]
