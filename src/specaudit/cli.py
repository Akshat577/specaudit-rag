"""Typer CLI for SpecAudit RAG ingestion, querying, evaluation, and server startup."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from specaudit.config import get_settings
from specaudit.eval.evaluator import run_ablation_benchmark, run_parser_ablation
from specaudit.models import QueryRequest, RetrievalMode
from specaudit.service import SpecAuditService

app = typer.Typer(help="SpecAudit RAG: Hybrid Search, Reranking & Evaluation CLI")
console = Console()


@app.command()
def ingest(
    path: Annotated[Path, typer.Option(help="File or directory to ingest")] = Path("./data/corpus"),
    recreate: Annotated[bool, typer.Option(help="Drop and recreate Qdrant collection first")] = False,
) -> None:
    """Ingest engineering specifications (.md, .txt, .pdf) into Qdrant."""
    service = SpecAuditService(get_settings())
    result = service.ingest_path(path=path, recreate=recreate)
    console.print(
        f"[green]Indexed {result.chunks_indexed} chunks from "
        f"{result.documents_processed} documents into '{result.collection_name}' "
        f"in {result.elapsed_ms:.1f} ms.[/green]"
    )


@app.command()
def query(
    question: Annotated[str, typer.Argument(help="Technical specification query")],
    mode: Annotated[RetrievalMode, typer.Option(help="Retrieval mode")] = RetrievalMode.HYBRID_RERANK,
    top_k: Annotated[int, typer.Option(help="Number of chunks to return")] = 5,
    expand: Annotated[bool, typer.Option(help="Enable technical acronym query expansion")] = True,
) -> None:
    """Query the indexed specifications and print citations + latency breakdown."""
    service = SpecAuditService(get_settings())
    service.ensure_corpus_indexed()
    resp = service.query(
        QueryRequest(query=question, mode=mode, top_k=top_k, use_query_expansion=expand)
    )
    console.print(f"\n[bold cyan]Mode:[/bold cyan] {resp.mode.value} | [bold]Confidence:[/bold] {resp.confidence:.3f} | [bold]Abstained:[/bold] {resp.abstained}")
    console.print(f"[bold]Answer:[/bold]\n{resp.answer}\n")
    if resp.citations:
        table = Table(title="Grounded Citations")
        table.add_column("Chunk ID", style="dim")
        table.add_column("Document")
        table.add_column("Section")
        table.add_column("Score", justify="right")
        for cit in resp.citations:
            table.add_row(cit.chunk_id, cit.doc_title, cit.section, f"{cit.score:.3f}")
        console.print(table)
    console.print(
        f"[dim]Latency (ms) -> rewrite: {resp.latency.query_rewrite_ms}, "
        f"retrieval: {resp.latency.retrieval_ms}, rerank: {resp.latency.rerank_ms}, "
        f"gen: {resp.latency.generation_ms}, total: {resp.latency.total_ms}[/dim]\n"
    )


@app.command()
def evaluate(
    top_k: Annotated[int, typer.Option(help="Top-K cutoff for IR metrics")] = 5,
    tune_dev: Annotated[bool, typer.Option(help="Tune abstention threshold on dev split only")] = True,
    llm_judge: Annotated[bool, typer.Option(help="Run LLM-as-a-Judge faithfulness (requires API key)")] = False,
    gate: Annotated[bool, typer.Option(help="Exit non-zero if CI quality gate fails")] = False,
) -> None:
    """Tune threshold on dev (if enabled) and run held-out test ablation benchmark."""
    service = SpecAuditService(get_settings())
    report = run_ablation_benchmark(
        service=service,
        top_k=top_k,
        tune_on_dev=tune_dev,
        use_llm_judge=llm_judge,
        write_reports=True,
    )

    table = Table(
        title=(
            f"SpecAudit RAG Held-Out Test Ablation (Top-{top_k} | "
            f"Threshold={report.score_threshold} | Parser={report.pdf_parser})"
        )
    )
    for col in [
        "Mode",
        "Hit@K",
        "MRR@K",
        "NDCG@K",
        "KW Cov",
        "Num Acc",
        "Faith",
        "Abstain Acc",
        "p50/p95 ms",
    ]:
        table.add_column(col, justify="right" if col != "Mode" else "left")

    for s in report.summaries:
        table.add_row(
            s.mode.value,
            f"{s.hit_rate_at_k:.3f} ({s.hit_count_str})",
            f"{s.mrr_at_k:.3f}",
            f"{s.ndcg_at_k:.3f}",
            f"{s.keyword_coverage:.3f}",
            f"{s.numeric_correctness:.3f}",
            f"{s.faithfulness_score:.3f}",
            f"{s.abstention_accuracy:.3f} ({s.abstention_count_str})",
            f"{s.p50_latency_ms:.1f} / {s.p95_latency_ms:.1f}",
        )
    console.print(table)
    for chk in report.gate_checks:
        style = "green" if chk.startswith("PASS") else "red"
        console.print(f"[{style}]{chk}[/{style}]")

    if gate and not report.gate_passed:
        raise typer.Exit(code=1)


@app.command(name="compare-parsers")
def compare_parsers(
    top_k: Annotated[int, typer.Option(help="Top-K cutoff")] = 5,
    threshold: Annotated[float | None, typer.Option(help="Rerank abstention threshold")] = None,
) -> None:
    """Compare pypdf vs pymupdf4llm on the real PDF corpus."""
    service = SpecAuditService(get_settings())
    rows = run_parser_ablation(service=service, top_k=top_k, score_threshold=threshold)
    table = Table(title="PDF Parser Ablation (hybrid_rerank)")
    for col in ["Parser", "Chunks", "Ingest ms", "Hit@K", "MRR@K", "KW Cov", "Num Acc", "Abstain"]:
        table.add_column(col, justify="right" if col != "Parser" else "left")
    for r in rows:
        table.add_row(
            r["parser"],
            str(r["chunks_indexed"]),
            f"{r['ingest_ms']:.0f}",
            f"{r['hit_rate']:.3f} ({r['hit_count']})",
            f"{r['mrr']:.3f}",
            f"{r['keyword_coverage']:.3f}",
            f"{r['numeric_correctness']:.3f}",
            f"{r['abstention_accuracy']:.3f} ({r['abstention_count']})",
        )
    console.print(table)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
) -> None:
    """Start the FastAPI backend and SpecAudit Inspector UI."""
    uvicorn.run("specaudit.api.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
