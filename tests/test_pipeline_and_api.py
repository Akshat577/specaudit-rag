"""Integration tests for Qdrant hybrid search, reranking, evaluation, and FastAPI."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from specaudit.api.app import create_app
from specaudit.config import Settings
from specaudit.eval.evaluator import run_ablation_benchmark
from specaudit.models import QueryRequest, RetrievalMode
from specaudit.service import SpecAuditService


def _build_test_service(tmp_path: Path) -> SpecAuditService:
    mini_corpus = tmp_path / "mini_corpus"
    mini_corpus.mkdir()
    (mini_corpus / "rohm_sct3080al.md").write_text(
        "# SCT3080AL Datasheet\n\n| Parameter | Value |\n| :--- | :--- |\n| VDSS | 650 V |\n| RDS(on) | 80 mOhm |\n",
        encoding="utf-8",
    )
    (mini_corpus / "arxiv_1902_06831_llzo_bi.md").write_text(
        "# Bi-doped LLZO\n\nLi6.25La3Zr1.25Bi0.75O12 achieves ionic conductivity of 2.0e-4 S/cm at 27 C.\n",
        encoding="utf-8",
    )

    mini_dev = tmp_path / "dev.json"
    mini_test = tmp_path / "test.json"
    cases = [
        {
            "id": "T1",
            "query": "What is the RDS(on) of SCT3080AL?",
            "category": "exact_part_lookup",
            "expected_doc_ids": ["rohm_sct3080al"],
            "expected_keywords": ["80"],
            "expected_numbers": ["80"],
            "should_abstain": False,
        },
        {
            "id": "T2",
            "query": "What is the RDS(on) of unindexed SCT3080AR?",
            "category": "near_miss_negative",
            "expected_doc_ids": [],
            "expected_keywords": [],
            "expected_numbers": [],
            "should_abstain": True,
        },
    ]
    mini_dev.write_text(json.dumps(cases), encoding="utf-8")
    mini_test.write_text(json.dumps(cases), encoding="utf-8")

    settings = Settings(
        qdrant_path=":memory:",
        qdrant_collection="test_specaudit",
        embedding_provider="hash",
        reranker_provider="lexical",
        rerank_score_threshold=-2.5,
        llm_provider="extractive",
        corpus_dir=str(mini_corpus),
        dev_dataset_path=str(mini_dev),
        test_dataset_path=str(mini_test),
        golden_dataset_path=str(mini_test),
        reports_dir=str(tmp_path / "reports"),
        trace_log_path=str(tmp_path / "traces" / "traces.jsonl"),
    )
    svc = SpecAuditService(settings=settings)
    svc.ingest_path(mini_corpus, recreate=True)
    return svc


def test_hybrid_rerank_retrieves_exact_part_and_abstains_on_missing_part(tmp_path: Path) -> None:
    svc = _build_test_service(tmp_path)
    resp = svc.query(
        QueryRequest(
            query="What is the RDS(on) of SCT3080AL?",
            mode=RetrievalMode.HYBRID_RERANK,
            top_k=3,
        )
    )
    assert resp.abstained is False
    assert resp.citations
    assert resp.retrieved_chunks[0].doc_id == "rohm_sct3080al"
    assert "80" in resp.answer

    # Missing part ID guardrail
    miss = svc.query(
        QueryRequest(
            query="What is the RDS(on) of SCT3080AR?",
            mode=RetrievalMode.HYBRID_RERANK,
            top_k=3,
        )
    )
    assert miss.abstained is True
    assert len(svc.tracer.read_recent(limit=5)) == 2


def test_ablation_benchmark_and_api_endpoints(tmp_path: Path) -> None:
    svc = _build_test_service(tmp_path)
    report = run_ablation_benchmark(service=svc, top_k=3, tune_on_dev=True, write_reports=True)
    assert len(report.summaries) == 4
    assert report.threshold_tuned_on_dev is True
    assert (tmp_path / "reports" / "benchmark_report.md").exists()

    app = create_app(settings=svc.settings, service=svc)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["indexed_chunks"] > 0

        q_res = client.post(
            "/api/query",
            json={
                "query": "What is the ionic conductivity of Li6.25La3Zr1.25Bi0.75O12?",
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
