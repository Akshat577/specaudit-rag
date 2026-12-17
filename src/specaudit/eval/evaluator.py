"""Ablation benchmark & CI/CD regression harness (IR metrics + grounding/abstention)."""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from specaudit.models import (
    BenchmarkReport,
    EvalCase,
    EvalCaseResult,
    ModeBenchmarkSummary,
    QueryRequest,
    RetrievalMode,
)
from specaudit.service import SpecAuditService

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_.][a-zA-Z0-9]+)*")


def load_golden_dataset(path: Path) -> list[EvalCase]:
    """Load ground-truth evaluation queries from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in raw]


def _compute_ndcg(retrieved_doc_ids: list[str], expected_doc_ids: set[str], k: int) -> float:
    if not expected_doc_ids:
        return 1.0
    dcg = 0.0
    seen_relevant: set[str] = set()
    for idx, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in expected_doc_ids and doc_id not in seen_relevant:
            dcg += 1.0 / math.log2(idx + 1)
            seen_relevant.add(doc_id)
    ideal_hits = min(len(expected_doc_ids), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return round(dcg / idcg, 4) if idcg > 0 else 0.0


def _compute_faithfulness_proxy(answer: str, contexts: list[str]) -> float:
    """Measure lexical grounding ratio of answer content tokens against retrieved context."""
    ans_tokens = [t for t in TOKEN_RE.findall(answer.lower()) if len(t) >= 3]
    if not ans_tokens:
        return 0.0
    ctx_tokens = set(TOKEN_RE.findall(" ".join(contexts).lower()))
    stopwords = {
        "the", "and", "for", "with", "that", "this", "from", "based",
        "retrieved", "engineering", "specifications", "are", "was", "were",
    }
    meaningful = [t for t in ans_tokens if t not in stopwords]
    if not meaningful:
        return 1.0
    grounded = sum(1 for t in meaningful if t in ctx_tokens)
    return round(grounded / len(meaningful), 4)


def evaluate_mode(
    service: SpecAuditService,
    cases: list[EvalCase],
    mode: RetrievalMode,
    top_k: int = 5,
    score_threshold: float | None = None,
) -> tuple[ModeBenchmarkSummary, list[EvalCaseResult]]:
    """Run all evaluation cases under a single retrieval mode and summarize metrics."""
    results: list[EvalCaseResult] = []

    for case in cases:
        req = QueryRequest(
            query=case.query,
            mode=mode,
            top_k=top_k,
            use_query_expansion=True,
            enable_guardrail=(mode == RetrievalMode.HYBRID_RERANK),
            score_threshold=score_threshold,
        )
        resp = service.query(req, record_trace=False)
        retrieved_docs = [c.doc_id for c in resp.retrieved_chunks]
        expected_set = set(case.expected_doc_ids)

        if case.should_abstain:
            hit = not resp.abstained  # N/A, tracked via abstention_accuracy
            recall = 1.0 if resp.abstained else 0.0
            rr = 1.0 if resp.abstained else 0.0
            ndcg = 1.0 if resp.abstained else 0.0
            kw_cov = 1.0 if resp.abstained else 0.0
            faith = 1.0 if resp.abstained else 0.0
        else:
            unique_retrieved = set(retrieved_docs)
            hit = bool(expected_set & unique_retrieved)
            recall = len(expected_set & unique_retrieved) / len(expected_set) if expected_set else 1.0
            rr = 0.0
            for rank_idx, doc_id in enumerate(retrieved_docs, start=1):
                if doc_id in expected_set:
                    rr = 1.0 / rank_idx
                    break
            ndcg = _compute_ndcg(retrieved_docs, expected_set, top_k)

            joined_ctx = " ".join(c.content for c in resp.retrieved_chunks).lower()
            if case.expected_keywords:
                matched_kw = sum(1 for kw in case.expected_keywords if kw.lower() in joined_ctx)
                kw_cov = matched_kw / len(case.expected_keywords)
            else:
                kw_cov = 1.0

            faith = (
                0.0
                if resp.abstained
                else _compute_faithfulness_proxy(
                    resp.answer, [c.content for c in resp.retrieved_chunks]
                )
            )

        top_rerank = resp.retrieved_chunks[0].rerank_score if resp.retrieved_chunks else None
        results.append(
            EvalCaseResult(
                case_id=case.id,
                category=case.category,
                should_abstain=case.should_abstain,
                abstained=resp.abstained,
                hit_at_k=hit,
                recall_at_k=round(recall, 4),
                reciprocal_rank=round(rr, 4),
                ndcg_at_k=round(ndcg, 4),
                keyword_coverage=round(kw_cov, 4),
                faithfulness_proxy=round(faith, 4),
                latency_ms=resp.latency.total_ms,
                top_rerank_score=top_rerank,
            )
        )

    ans_res = [r for r in results if not r.should_abstain]
    unans_res = [r for r in results if r.should_abstain]
    latencies = [r.latency_ms for r in results] or [0.0]

    correct_abstentions = sum(
        1 for r in results if r.abstained == r.should_abstain
    )

    summary = ModeBenchmarkSummary(
        mode=mode,
        total_cases=len(results),
        answerable_cases=len(ans_res),
        unanswerable_cases=len(unans_res),
        hit_rate_at_k=round(sum(1 for r in ans_res if r.hit_at_k) / max(1, len(ans_res)), 4),
        mean_recall_at_k=round(sum(r.recall_at_k for r in ans_res) / max(1, len(ans_res)), 4),
        mrr_at_k=round(sum(r.reciprocal_rank for r in ans_res) / max(1, len(ans_res)), 4),
        ndcg_at_k=round(sum(r.ndcg_at_k for r in ans_res) / max(1, len(ans_res)), 4),
        keyword_coverage=round(sum(r.keyword_coverage for r in ans_res) / max(1, len(ans_res)), 4),
        faithfulness_score=round(
            sum(r.faithfulness_proxy for r in ans_res) / max(1, len(ans_res)), 4
        ),
        abstention_accuracy=round(correct_abstentions / max(1, len(results)), 4),
        p50_latency_ms=round(float(np.percentile(latencies, 50)), 2),
        p95_latency_ms=round(float(np.percentile(latencies, 95)), 2),
    )
    return summary, results


def run_ablation_benchmark(
    service: SpecAuditService,
    dataset_path: Path | None = None,
    top_k: int = 5,
    score_threshold: float | None = None,
    modes: list[RetrievalMode] | None = None,
    write_reports: bool = True,
) -> BenchmarkReport:
    """Execute full ablation benchmark across retrieval modes and enforce CI quality gates."""
    service.ensure_corpus_indexed()
    ds_path = dataset_path or Path(service.settings.golden_dataset_path)
    cases = load_golden_dataset(ds_path)
    threshold = (
        score_threshold if score_threshold is not None else service.settings.rerank_score_threshold
    )
    selected_modes = modes or [
        RetrievalMode.DENSE,
        RetrievalMode.SPARSE,
        RetrievalMode.HYBRID,
        RetrievalMode.HYBRID_RERANK,
    ]

    summaries: list[ModeBenchmarkSummary] = []
    for m in selected_modes:
        summary, _ = evaluate_mode(
            service=service,
            cases=cases,
            mode=m,
            top_k=top_k,
            score_threshold=threshold,
        )
        summaries.append(summary)

    by_mode = {s.mode: s for s in summaries}
    gate_checks: list[str] = []
    gate_passed = True

    if RetrievalMode.HYBRID_RERANK in by_mode:
        hr = by_mode[RetrievalMode.HYBRID_RERANK]
        if hr.hit_rate_at_k < 0.85:
            gate_passed = False
            gate_checks.append(f"FAIL: hybrid_rerank Hit@{top_k} = {hr.hit_rate_at_k:.3f} < 0.850")
        else:
            gate_checks.append(f"PASS: hybrid_rerank Hit@{top_k} = {hr.hit_rate_at_k:.3f} >= 0.850")

        if hr.abstention_accuracy < 0.85:
            gate_passed = False
            gate_checks.append(
                f"FAIL: hybrid_rerank Abstention Acc = {hr.abstention_accuracy:.3f} < 0.850"
            )
        else:
            gate_checks.append(
                f"PASS: hybrid_rerank Abstention Acc = {hr.abstention_accuracy:.3f} >= 0.850"
            )

        if hr.faithfulness_score < 0.80:
            gate_passed = False
            gate_checks.append(
                f"FAIL: hybrid_rerank Faithfulness = {hr.faithfulness_score:.3f} < 0.800"
            )
        else:
            gate_checks.append(
                f"PASS: hybrid_rerank Faithfulness = {hr.faithfulness_score:.3f} >= 0.800"
            )

        if RetrievalMode.DENSE in by_mode:
            dense = by_mode[RetrievalMode.DENSE]
            if hr.mrr_at_k < dense.mrr_at_k:
                gate_passed = False
                gate_checks.append(
                    f"FAIL: hybrid_rerank MRR ({hr.mrr_at_k:.3f}) < dense MRR ({dense.mrr_at_k:.3f})"
                )
            else:
                gate_checks.append(
                    f"PASS: hybrid_rerank MRR ({hr.mrr_at_k:.3f}) >= dense MRR ({dense.mrr_at_k:.3f})"
                )

    report = BenchmarkReport(
        generated_at=datetime.now(UTC).isoformat(),
        top_k=top_k,
        score_threshold=threshold,
        summaries=summaries,
        gate_passed=gate_passed,
        gate_checks=gate_checks,
    )

    if write_reports:
        reports_dir = Path(service.settings.reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "benchmark_results.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )
        (reports_dir / "benchmark_report.md").write_text(
            render_markdown_report(report), encoding="utf-8"
        )

    return report


def render_markdown_report(report: BenchmarkReport) -> str:
    """Format BenchmarkReport into a Markdown table for README and CI summaries."""
    lines = [
        "# SpecAudit RAG — Ablation Benchmark Report",
        "",
        f"- **Generated At:** `{report.generated_at}`",
        f"- **Top-K:** `{report.top_k}` | **Rerank Threshold:** `{report.score_threshold}`",
        f"- **CI Quality Gate:** `{'PASSED' if report.gate_passed else 'FAILED'}`",
        "",
        "| Retrieval Mode | Hit@K | Recall@K | MRR@K | NDCG@K | Keyword Cov | Faithfulness | Abstention Acc | p50 (ms) | p95 (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in report.summaries:
        lines.append(
            f"| `{s.mode.value}` | {s.hit_rate_at_k:.3f} | {s.mean_recall_at_k:.3f} | "
            f"{s.mrr_at_k:.3f} | {s.ndcg_at_k:.3f} | {s.keyword_coverage:.3f} | "
            f"{s.faithfulness_score:.3f} | {s.abstention_accuracy:.3f} | "
            f"{s.p50_latency_ms:.1f} | {s.p95_latency_ms:.1f} |"
        )
    lines.extend(["", "## Quality Gate Checks", ""])
    for chk in report.gate_checks:
        lines.append(f"- {chk}")
    lines.append("")
    return "\n".join(lines)
