"""Integration tests for Qdrant hybrid search, reranking, evaluation, and FastAPI."""

from pathlib import Path

from fastapi.testclient import TestClient

from specaudit.api.app import create_app
from specaudit.config import Settings
from specaudit.eval.evaluator import run_ablation_benchmark
from specaudit.models import QueryRequest, RetrievalMode
from specaudit.service import SpecAuditService


def _build_test_service(tmp_path: Path) -> SpecAuditService:
    root = Path(__file__).resolve().parents[1]
    settings = Settings(
        qdrant_path=":memory:",
        qdrant_collection="test_specaudit",
        embedding_provider="hash",
        reranker_provider="lexical",
        rerank_score_threshold=-2.5,
        llm_provider="extractive",
        corpus_dir=str(root / "data" / "corpus"),
        golden_dataset_path=str(root / "data" / "eval" / "golden_dataset.json"),
        reports_dir=str(tmp_path / "reports"),
        trace_log_path=str(tmp_path / "traces" / "traces.jsonl"),
    )
    svc = SpecAuditService(settings=settings)
    svc.ingest_path(Path(settings.corpus_dir), recreate=True)
    return svc


def test_hybrid_rerank_retrieves_exact_part_and_records_trace(tmp_path: Path) -> None:
    svc = _build_test_service(tmp_path)
    resp = svc.query(
        QueryRequest(
            query="What triggers fault code FLT-104 on BMS-CTRL-X4?",
            mode=RetrievalMode.HYBRID_RERANK,
            top_k=3,
        )
    )
    assert resp.abstained is False
    assert resp.citations
    assert resp.retrieved_chunks[0].doc_id == "02_lfp_48v_bms_spec"
    assert "95 A" in resp.answer or "95" in resp.retrieved_chunks[0].content
    traces = svc.tracer.read_recent(limit=5)
    assert len(traces) == 1
    assert traces[0]["trace_id"] == resp.trace_id


def test_ablation_benchmark_and_api_endpoints(tmp_path: Path) -> None:
    svc = _build_test_service(tmp_path)
    report = run_ablation_benchmark(service=svc, top_k=5, write_reports=True)
    assert len(report.summaries) == 4
    assert (tmp_path / "reports" / "benchmark_report.md").exists()

    app = create_app(settings=svc.settings, service=svc)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["indexed_chunks"] > 0

        q_res = client.post(
            "/api/query",
            json={
                "query": "What is the CISPR 25 Class 3 limit on INV-800-G2?",
                "mode": "hybrid_rerank",
                "top_k": 3,
            },
        )
        assert q_res.status_code == 200
        body = q_res.json()
        assert body["abstained"] is False
        assert body["citations"]

        ab_res = client.get("/api/ablation")
        assert ab_res.status_code == 200
        assert len(ab_res.json()["summaries"]) == 4

        tr_res = client.get("/api/traces")
        assert tr_res.status_code == 200
        assert len(tr_res.json()["traces"]) >= 1
