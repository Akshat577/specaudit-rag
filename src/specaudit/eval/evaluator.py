"""Ablation benchmark, dev-set threshold tuning, Wilson CIs, numeric & LLM-judge eval."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np

from specaudit.guardrails.safety import _missing_explicit_part_ids, scan_prompt_injection
from specaudit.models import (
    BenchmarkReport,
    ConfidenceInterval,
    EvalCase,
    EvalCaseResult,
    ModeBenchmarkSummary,
    QueryRequest,
    RetrievalMode,
)
from specaudit.service import SpecAuditService

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_.][a-zA-Z0-9]+)*")


def load_eval_dataset(path: Path) -> list[EvalCase]:
    """Load ground-truth evaluation queries from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in raw]


def load_golden_dataset(path: Path) -> list[EvalCase]:
    """Backward-compatible alias for load_eval_dataset."""
    return load_eval_dataset(path)


def wilson_ci(hits: int, total: int, z: float = 1.96) -> ConfidenceInterval:
    """Compute exact 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return ConfidenceInterval(hits=0, total=0, proportion=0.0, ci_low=0.0, ci_high=0.0)
    p = hits / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return ConfidenceInterval(
        hits=hits,
        total=total,
        proportion=round(p, 4),
        ci_low=round(max(0.0, center - half_width), 4),
        ci_high=round(min(1.0, center + half_width), 4),
    )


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


def _check_numeric_correctness(answer: str, expected_numbers: list[str]) -> float:
    """Check fraction of expected numeric values present as standalone numbers in answer."""
    if not expected_numbers:
        return 1.0
    norm_ans = unicodedata.normalize("NFKC", answer).lower()
    matched = 0
    for num in expected_numbers:
        escaped = re.escape(num.lower())
        if re.search(rf"(?<!\d){escaped}(?!\d)", norm_ans):
            matched += 1
    return round(matched / len(expected_numbers), 4)


def _judge_faithfulness_with_llm(
    query: str,
    answer: str,
    contexts: list[str],
    service: SpecAuditService,
) -> float | None:
    """Score faithfulness [0, 1] via Gemini/OpenAI LLM-as-a-Judge when API keys exist."""
    cfg = service.settings
    judge_prompt = (
        "Score how faithfully the ANSWER is supported solely by the CONTEXT (0.0 = hallucinated, "
        "1.0 = every factual claim and number is directly supported). "
        'Return JSON only: {"faithfulness": <float 0.0 to 1.0>}.\n\n'
        f"QUERY: {query}\nANSWER: {answer}\nCONTEXT:\n" + "\n---\n".join(contexts[:3])
    )
    try:
        if cfg.gemini_api_key:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{cfg.llm_model}:generateContent?key={cfg.gemini_api_key}"
            )
            resp = httpx.post(
                url,
                json={
                    "contents": [{"parts": [{"text": judge_prompt}]}],
                    "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            return float(json.loads(txt)["faithfulness"])
        if cfg.openai_api_key:
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {cfg.openai_api_key}"},
                json={
                    "model": "gpt-4o-mini",
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": judge_prompt}],
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            txt = resp.json()["choices"][0]["message"]["content"]
            return float(json.loads(txt)["faithfulness"])
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError):
        return None
    return None


def _summarize_results(
    mode: RetrievalMode,
    results: list[EvalCaseResult],
) -> ModeBenchmarkSummary:
    ans_res = [r for r in results if not r.should_abstain]
    unans_res = [r for r in results if r.should_abstain]
    latencies = [r.latency_ms for r in results] or [0.0]

    hit_count = sum(1 for r in ans_res if r.hit_at_k)
    abstain_correct = sum(1 for r in results if r.abstained == r.should_abstain)
    hit_ci = wilson_ci(hit_count, len(ans_res))
    abstain_ci = wilson_ci(abstain_correct, len(results))

    llm_scores = [r.llm_judge_faithfulness for r in ans_res if r.llm_judge_faithfulness is not None]

    return ModeBenchmarkSummary(
        mode=mode,
        total_cases=len(results),
        answerable_cases=len(ans_res),
        unanswerable_cases=len(unans_res),
        hit_rate_at_k=hit_ci.proportion,
        hit_count_str=f"{hit_count}/{len(ans_res)}",
        hit_ci_95=hit_ci,
        mean_recall_at_k=round(sum(r.recall_at_k for r in ans_res) / max(1, len(ans_res)), 4),
        mrr_at_k=round(sum(r.reciprocal_rank for r in ans_res) / max(1, len(ans_res)), 4),
        ndcg_at_k=round(sum(r.ndcg_at_k for r in ans_res) / max(1, len(ans_res)), 4),
        keyword_coverage=round(sum(r.keyword_coverage for r in ans_res) / max(1, len(ans_res)), 4),
        numeric_correctness=round(
            sum(r.numeric_correctness for r in ans_res) / max(1, len(ans_res)), 4
        ),
        faithfulness_score=round(
            sum(r.faithfulness_proxy for r in ans_res) / max(1, len(ans_res)), 4
        ),
        llm_judge_faithfulness=(
            round(sum(llm_scores) / len(llm_scores), 4) if llm_scores else None
        ),
        abstention_accuracy=abstain_ci.proportion,
        abstention_count_str=f"{abstain_correct}/{len(results)}",
        abstention_ci_95=abstain_ci,
        p50_latency_ms=round(float(np.percentile(latencies, 50)), 2),
        p95_latency_ms=round(float(np.percentile(latencies, 95)), 2),
    )


def tune_threshold_on_dev(
    service: SpecAuditService,
    dev_cases: list[EvalCase],
    top_k: int = 5,
) -> tuple[float, ModeBenchmarkSummary, list[EvalCaseResult]]:
    """Sweep cross-encoder rerank score threshold on dev split ONLY (never on test)."""
    raw_records: list[tuple[EvalCase, float | None, bool]] = []
    for case in dev_cases:
        resp = service.query(
            QueryRequest(
                query=case.query,
                mode=RetrievalMode.HYBRID_RERANK,
                top_k=top_k,
                use_query_expansion=True,
                enable_guardrail=False,
            ),
            record_trace=False,
        )
        top_score = resp.retrieved_chunks[0].rerank_score if resp.retrieved_chunks else None
        hard_block = bool(scan_prompt_injection(case.query)) or bool(
            _missing_explicit_part_ids(case.query, resp.retrieved_chunks)
        )
        raw_records.append((case, top_score, hard_block))

    candidate_thresholds = [round(-8.0 + 0.25 * i, 2) for i in range(49)]  # -8.0 .. +4.0
    best_threshold = service.settings.rerank_score_threshold
    best_score = -1.0

    for thr in candidate_thresholds:
        ans_ok = 0
        ans_tot = 0
        unans_ok = 0
        unans_tot = 0
        for case, top_s, hard_block in raw_records:
            pred_abstain = hard_block or (top_s is None) or (top_s < thr)
            if case.should_abstain:
                unans_tot += 1
                if pred_abstain:
                    unans_ok += 1
            else:
                ans_tot += 1
                if not pred_abstain:
                    ans_ok += 1
        ans_acc = ans_ok / max(1, ans_tot)
        unans_acc = unans_ok / max(1, unans_tot)
        balanced = 0.5 * ans_acc + 0.5 * unans_acc
        # Prefer higher balanced accuracy; break ties toward conservative negative threshold near -2.5
        composite = balanced - 0.0005 * abs(thr - (-2.5))
        if composite > best_score:
            best_score = composite
            best_threshold = thr

    dev_abs_ok = sum(
        1
        for case, top_s, hard_block in raw_records
        if (hard_block or (top_s is None) or (top_s < best_threshold)) == case.should_abstain
    )
    dev_ci = wilson_ci(dev_abs_ok, len(dev_cases))
    dev_summary = ModeBenchmarkSummary(
        mode=RetrievalMode.HYBRID_RERANK,
        total_cases=len(dev_cases),
        answerable_cases=sum(1 for c in dev_cases if not c.should_abstain),
        unanswerable_cases=sum(1 for c in dev_cases if c.should_abstain),
        hit_rate_at_k=0.0,
        mean_recall_at_k=0.0,
        mrr_at_k=0.0,
        ndcg_at_k=0.0,
        keyword_coverage=0.0,
        numeric_correctness=0.0,
        faithfulness_score=0.0,
        abstention_accuracy=dev_ci.proportion,
        abstention_count_str=f"{dev_abs_ok}/{len(dev_cases)}",
        abstention_ci_95=dev_ci,
        p50_latency_ms=0.0,
        p95_latency_ms=0.0,
    )
    return best_threshold, dev_summary, []


def evaluate_mode(
    service: SpecAuditService,
    cases: list[EvalCase],
    mode: RetrievalMode,
    top_k: int = 5,
    score_threshold: float | None = None,
    use_llm_judge: bool = False,
) -> tuple[ModeBenchmarkSummary, list[EvalCaseResult]]:
    """Run all evaluation cases under a single retrieval mode and summarize metrics."""
    results: list[EvalCaseResult] = []

    for case in cases:
        req = QueryRequest(
            query=case.query,
            mode=mode,
            top_k=top_k,
            use_query_expansion=True,
            enable_guardrail=(mode in {RetrievalMode.HYBRID_RERANK, RetrievalMode.DENSE}),
            score_threshold=score_threshold,
        )
        resp = service.query(req, record_trace=False)
        retrieved_docs = [c.doc_id for c in resp.retrieved_chunks]
        expected_set = set(case.expected_doc_ids)

        if case.should_abstain:
            hit = not resp.abstained
            recall = 1.0 if resp.abstained else 0.0
            rr = 1.0 if resp.abstained else 0.0
            ndcg = 1.0 if resp.abstained else 0.0
            kw_cov = 1.0 if resp.abstained else 0.0
            num_ok = 1.0 if resp.abstained else 0.0
            faith = 1.0 if resp.abstained else 0.0
            llm_faith = None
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

            joined_ctx = unicodedata.normalize(
                "NFKC", " ".join(c.content for c in resp.retrieved_chunks)
            ).lower()
            if case.expected_keywords:
                matched_kw = sum(1 for kw in case.expected_keywords if kw.lower() in joined_ctx)
                kw_cov = matched_kw / len(case.expected_keywords)
            else:
                kw_cov = 1.0

            if resp.abstained:
                num_ok = 0.0
                faith = 0.0
                llm_faith = None
            else:
                num_ok = _check_numeric_correctness(resp.answer, case.expected_numbers)
                faith = _compute_faithfulness_proxy(
                    resp.answer, [c.content for c in resp.retrieved_chunks]
                )
                llm_faith = (
                    _judge_faithfulness_with_llm(
                        case.query,
                        resp.answer,
                        [c.content for c in resp.retrieved_chunks],
                        service,
                    )
                    if use_llm_judge
                    else None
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
                numeric_correctness=round(num_ok, 4),
                faithfulness_proxy=round(faith, 4),
                llm_judge_faithfulness=llm_faith,
                latency_ms=resp.latency.total_ms,
                top_rerank_score=top_rerank,
                retrieved_doc_ids=retrieved_docs,
            )
        )

    return _summarize_results(mode, results), results


def run_ablation_benchmark(
    service: SpecAuditService,
    dataset_path: Path | None = None,
    dev_dataset_path: Path | None = None,
    top_k: int = 5,
    score_threshold: float | None = None,
    tune_on_dev: bool = True,
    use_llm_judge: bool = False,
    modes: list[RetrievalMode] | None = None,
    write_reports: bool = True,
) -> BenchmarkReport:
    """Tune threshold on dev (optional), evaluate held-out test set, and check CI gates."""
    service.ensure_corpus_indexed()

    dev_path = dev_dataset_path or Path(service.settings.dev_dataset_path)
    test_path = dataset_path or Path(service.settings.test_dataset_path)

    dev_abstention_str = ""
    tuned = False
    if tune_on_dev and score_threshold is None and dev_path.exists():
        dev_cases = load_eval_dataset(dev_path)
        threshold, dev_summary, _ = tune_threshold_on_dev(
            service=service, dev_cases=dev_cases, top_k=top_k
        )
        tuned = True
        dev_abstention_str = dev_summary.abstention_count_str
    else:
        threshold = (
            score_threshold
            if score_threshold is not None
            else service.settings.rerank_score_threshold
        )

    test_cases = load_eval_dataset(test_path)
    selected_modes = modes or [
        RetrievalMode.DENSE,
        RetrievalMode.SPARSE,
        RetrievalMode.HYBRID,
        RetrievalMode.HYBRID_RERANK,
    ]

    summaries: list[ModeBenchmarkSummary] = []
    all_mode_results: dict[str, list[dict]] = {}
    for m in selected_modes:
        summary, case_results = evaluate_mode(
            service=service,
            cases=test_cases,
            mode=m,
            top_k=top_k,
            score_threshold=threshold,
            use_llm_judge=use_llm_judge,
        )
        summaries.append(summary)
        all_mode_results[m.value] = [r.model_dump() for r in case_results]

    by_mode = {s.mode: s for s in summaries}
    gate_checks: list[str] = []
    gate_passed = True

    if RetrievalMode.HYBRID_RERANK in by_mode:
        hr = by_mode[RetrievalMode.HYBRID_RERANK]
        if hr.hit_rate_at_k < 0.85:
            gate_passed = False
            gate_checks.append(
                f"FAIL: hybrid_rerank Hit@{top_k} = {hr.hit_rate_at_k:.3f} ({hr.hit_count_str}) < 0.850"
            )
        else:
            gate_checks.append(
                f"PASS: hybrid_rerank Hit@{top_k} = {hr.hit_rate_at_k:.3f} ({hr.hit_count_str}) >= 0.850"
            )

        if hr.abstention_accuracy < 0.85:
            gate_passed = False
            gate_checks.append(
                f"FAIL: hybrid_rerank Abstention Acc = {hr.abstention_accuracy:.3f} ({hr.abstention_count_str}) < 0.850"
            )
        else:
            gate_checks.append(
                f"PASS: hybrid_rerank Abstention Acc = {hr.abstention_accuracy:.3f} ({hr.abstention_count_str}) >= 0.850"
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
        dataset_split=test_path.stem,
        pdf_parser=service.settings.pdf_parser,
        top_k=top_k,
        score_threshold=threshold,
        threshold_tuned_on_dev=tuned,
        dev_abstention_count_str=dev_abstention_str,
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
        (reports_dir / "case_results.json").write_text(
            json.dumps(all_mode_results, indent=2), encoding="utf-8"
        )

    return report


def run_parser_ablation(
    service: SpecAuditService,
    dataset_path: Path | None = None,
    top_k: int = 5,
    score_threshold: float | None = None,
) -> list[dict]:
    """Compare pypdf vs pymupdf4llm on the real PDF corpus using identical retrieval settings."""
    test_path = dataset_path or Path(service.settings.test_dataset_path)
    test_cases = load_eval_dataset(test_path)
    threshold = (
        score_threshold if score_threshold is not None else service.settings.rerank_score_threshold
    )

    rows: list[dict] = []
    for parser_name in ("pypdf", "pymupdf4llm"):
        ingest_res = service.ingest_path(
            path=Path(service.settings.corpus_dir),
            recreate=True,
            pdf_parser=parser_name,  # type: ignore[arg-type]
        )
        summary, _ = evaluate_mode(
            service=service,
            cases=test_cases,
            mode=RetrievalMode.HYBRID_RERANK,
            top_k=top_k,
            score_threshold=threshold,
        )
        rows.append(
            {
                "parser": parser_name,
                "chunks_indexed": ingest_res.chunks_indexed,
                "ingest_ms": ingest_res.elapsed_ms,
                "hit_rate": summary.hit_rate_at_k,
                "hit_count": summary.hit_count_str,
                "mrr": summary.mrr_at_k,
                "ndcg": summary.ndcg_at_k,
                "keyword_coverage": summary.keyword_coverage,
                "numeric_correctness": summary.numeric_correctness,
                "abstention_accuracy": summary.abstention_accuracy,
                "abstention_count": summary.abstention_count_str,
            }
        )

    reports_dir = Path(service.settings.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    md_lines = [
        "# PDF Parser Ablation: `pypdf` vs `pymupdf4llm`",
        "",
        f"Evaluated on `{test_path.name}` ({len(test_cases)} queries) with `hybrid_rerank` (Top-{top_k}, threshold `{threshold}`):",
        "",
        "| PDF Parser | Chunks | Ingest Time (ms) | Hit@K (Count) | MRR@K | NDCG@K | Keyword Cov | Numeric Acc | Abstain Acc |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['parser']}` | {r['chunks_indexed']} | {r['ingest_ms']:.0f} | "
            f"{r['hit_rate']:.3f} ({r['hit_count']}) | {r['mrr']:.3f} | {r['ndcg']:.3f} | "
            f"{r['keyword_coverage']:.3f} | {r['numeric_correctness']:.3f} | "
            f"{r['abstention_accuracy']:.3f} ({r['abstention_count']}) |"
        )
    md_lines.append("")
    (reports_dir / "parser_ablation.md").write_text("\n".join(md_lines), encoding="utf-8")
    (reports_dir / "parser_ablation.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def render_markdown_report(report: BenchmarkReport) -> str:
    """Format BenchmarkReport with raw counts and 95% Wilson CIs into Markdown."""
    lines = [
        "# SpecAudit RAG — Held-Out Test Ablation Benchmark",
        "",
        f"- **Generated At:** `{report.generated_at}`",
        f"- **Split:** `{report.dataset_split}` | **PDF Parser:** `{report.pdf_parser}` | **Top-K:** `{report.top_k}`",
        f"- **Abstention Threshold:** `{report.score_threshold}` (`tuned_on_dev={report.threshold_tuned_on_dev}`"
        + (f", dev abstention `{report.dev_abstention_count_str}`" if report.dev_abstention_count_str else "")
        + ")",
        f"- **CI Quality Gate:** `{'PASSED' if report.gate_passed else 'FAILED'}`",
        "",
        "| Mode | Hit@K (95% CI) | Recall@K | MRR@K | NDCG@K | KW Cov | Numeric Acc | Faithfulness | Abstain Acc (95% CI) | p50 / p95 (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |",
    ]
    for s in report.summaries:
        hit_ci = (
            f"{s.hit_rate_at_k:.3f} ({s.hit_count_str}) [{s.hit_ci_95.ci_low:.2f}–{s.hit_ci_95.ci_high:.2f}]"
            if s.hit_ci_95
            else f"{s.hit_rate_at_k:.3f}"
        )
        abs_ci = (
            f"{s.abstention_accuracy:.3f} ({s.abstention_count_str}) [{s.abstention_ci_95.ci_low:.2f}–{s.abstention_ci_95.ci_high:.2f}]"
            if s.abstention_ci_95
            else f"{s.abstention_accuracy:.3f}"
        )
        lines.append(
            f"| `{s.mode.value}` | {hit_ci} | {s.mean_recall_at_k:.3f} | "
            f"{s.mrr_at_k:.3f} | {s.ndcg_at_k:.3f} | {s.keyword_coverage:.3f} | "
            f"{s.numeric_correctness:.3f} | {s.faithfulness_score:.3f} | "
            f"{abs_ci} | {s.p50_latency_ms:.1f} / {s.p95_latency_ms:.1f} |"
        )
    lines.extend(["", "## Quality Gate Checks", ""])
    for chk in report.gate_checks:
        lines.append(f"- {chk}")
    lines.append("")
    return "\n".join(lines)
