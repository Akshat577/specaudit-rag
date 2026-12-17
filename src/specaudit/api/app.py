"""FastAPI REST API & Inspector UI for SpecAudit RAG."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from specaudit.config import Settings, get_settings
from specaudit.eval.evaluator import run_ablation_benchmark
from specaudit.models import BenchmarkReport, IngestResponse, QueryRequest, QueryResponse
from specaudit.service import SpecAuditService

STATIC_DIR = Path(__file__).parent / "static"


def create_app(
    settings: Settings | None = None,
    service: SpecAuditService | None = None,
) -> FastAPI:
    """Application factory supporting dependency injection for testing."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_inst: FastAPI):
        svc = service or SpecAuditService(cfg)
        svc.ensure_corpus_indexed()
        app_inst.state.service = svc
        yield

    application = FastAPI(
        title="SpecAudit RAG API",
        version="0.1.0",
        description="Hybrid Retrieval (Dense + BM25 RRF), Cross-Encoder Reranking, Abstention Guardrails, and Evaluation API",
        lifespan=lifespan,
    )

    def _svc() -> SpecAuditService:
        return application.state.service

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

    @application.get("/health")
    async def health() -> dict[str, Any]:
        svc = _svc()
        return {
            "status": "ok",
            "collection": svc.settings.qdrant_collection,
            "indexed_chunks": svc.store.count_points(),
            "embedding_model": svc.settings.dense_model_name,
            "reranker_model": svc.settings.reranker_model_name,
            "llm_provider": svc.settings.llm_provider,
        }

    @application.post("/api/query", response_model=QueryResponse)
    async def query_specs(payload: QueryRequest) -> QueryResponse:
        return _svc().query(payload)

    @application.post("/api/ingest", response_model=IngestResponse)
    async def ingest_corpus(recreate: bool = False) -> IngestResponse:
        return _svc().ingest_path(recreate=recreate)

    @application.post("/api/upload", response_model=IngestResponse)
    async def upload_spec(file: Annotated[UploadFile, File(...)]) -> IngestResponse:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in {".md", ".txt", ".pdf"}:
            raise HTTPException(
                status_code=400,
                detail="Only .md, .txt, and .pdf files are supported.",
            )
        svc = _svc()
        dest_dir = Path(svc.settings.corpus_dir) / "uploads"
        dest_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(file.filename or "uploaded_spec.md").name
        dest_path = dest_dir / safe_name
        dest_path.write_bytes(await file.read())
        return svc.ingest_path(path=dest_path, recreate=False)

    @application.get("/api/ablation", response_model=BenchmarkReport)
    async def get_or_run_ablation(refresh: bool = False) -> BenchmarkReport:
        svc = _svc()
        report_file = Path(svc.settings.reports_dir) / "benchmark_results.json"
        if report_file.exists() and not refresh:
            return BenchmarkReport.model_validate(
                json.loads(report_file.read_text(encoding="utf-8"))
            )
        return run_ablation_benchmark(service=svc, write_reports=True)

    @application.get("/api/parser-ablation")
    async def get_parser_ablation() -> dict[str, Any]:
        svc = _svc()
        p_file = Path(svc.settings.reports_dir) / "parser_ablation.json"
        if not p_file.exists():
            return {"rows": []}
        return {"rows": json.loads(p_file.read_text(encoding="utf-8"))}

    @application.get("/api/traces")
    async def get_traces(limit: int = 20) -> dict[str, Any]:
        return {"traces": _svc().tracer.read_recent(limit=limit)}

    return application


app = create_app()
