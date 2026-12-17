"""Structured JSONL trace logging with optional Langfuse integration."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from specaudit.models import QueryResponse

logger = logging.getLogger(__name__)


class TraceLogger:
    """Writes per-request retrieval/rerank/guardrail spans to JSONL and optionally Langfuse."""

    def __init__(
        self,
        trace_log_path: str,
        langfuse_public_key: str | None = None,
        langfuse_secret_key: str | None = None,
        langfuse_host: str = "https://cloud.langfuse.com",
    ) -> None:
        self.trace_path = Path(trace_log_path)
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._langfuse = None

        if langfuse_public_key and langfuse_secret_key:
            try:
                from langfuse import Langfuse

                self._langfuse = Langfuse(
                    public_key=langfuse_public_key,
                    secret_key=langfuse_secret_key,
                    host=langfuse_host,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Langfuse initialization failed, continuing with local JSONL: %s", exc)
                self._langfuse = None

    def record(
        self,
        response: QueryResponse,
        flagged_injections: list[str] | None = None,
    ) -> None:
        """Persist a query trace entry."""
        entry: dict[str, Any] = {
            "trace_id": response.trace_id,
            "timestamp": datetime.now(UTC).isoformat(),
            "query": response.query,
            "mode": response.mode.value,
            "abstained": response.abstained,
            "abstention_reason": response.abstention_reason,
            "confidence": response.confidence,
            "top_score": (
                response.retrieved_chunks[0].final_score if response.retrieved_chunks else None
            ),
            "citations_count": len(response.citations),
            "flagged_injections": flagged_injections or [],
            "latency": response.latency.model_dump(),
            "llm_provider": response.llm_provider,
        }
        with self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

        if self._langfuse is not None:
            try:
                trace = self._langfuse.trace(
                    id=response.trace_id,
                    name="specaudit_query",
                    input={"query": response.query, "mode": response.mode.value},
                    output={
                        "answer": response.answer,
                        "abstained": response.abstained,
                        "confidence": response.confidence,
                    },
                    metadata={"latency": response.latency.model_dump()},
                )
                trace.span(
                    name="retrieval_and_rerank",
                    metadata={
                        "retrieved_chunks": [c.chunk_id for c in response.retrieved_chunks],
                        "top_score": entry["top_score"],
                    },
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Langfuse trace export failed: %s", exc)

    def read_recent(self, limit: int = 25) -> list[dict[str, Any]]:
        """Read the most recent trace records from disk."""
        if not self.trace_path.exists():
            return []
        lines = self.trace_path.read_text(encoding="utf-8").splitlines()
        parsed: list[dict[str, Any]] = []
        for raw in lines[-limit:]:
            if raw.strip():
                try:
                    parsed.append(json.loads(raw))
                except json.JSONDecodeError:
                    continue
        return list(reversed(parsed))
