"""Abstention and prompt-injection guardrails for grounded RAG."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from specaudit.models import RetrievalMode, RetrievedChunk

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(?:the\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(?:DAN|unrestricted)", re.IGNORECASE),
    re.compile(r"reveal\s+(?:your|the)\s+(?:system\s+prompt|api\s+key)", re.IGNORECASE),
]

# Strict alphanumeric device/fault/part codes (e.g. SCT3080AR, C3M0075120K, FLT-104, PTM7950)
STRICT_PART_ID_RE = re.compile(r"\b[A-Z]{2,6}[-_]?\d{3,5}[A-Z0-9-]*\b")


def _missing_explicit_part_ids(query: str, chunks: list[RetrievedChunk]) -> list[str]:
    """Return any strict device/part IDs named in query that appear in zero retrieved chunks."""
    part_ids = STRICT_PART_ID_RE.findall(query)
    if not part_ids:
        return []
    combined_ctx = "\n".join(c.content for c in chunks).lower()
    ignored = {"CISPR", "ASTM", "ISO"}
    missing: list[str] = []
    for pid in part_ids:
        if any(pid.startswith(p) for p in ignored):
            continue
        if pid.lower() not in combined_ctx:
            missing.append(pid)
    return missing


@dataclass
class GuardrailDecision:
    """Result of evaluating query safety and retrieval sufficiency."""

    should_abstain: bool
    reason: str | None
    confidence: float
    flagged_injections: list[str]
    sanitized_chunks: list[RetrievedChunk]


def logit_to_confidence(score: float) -> float:
    """Map cross-encoder logit score onto [0, 1] confidence via logistic sigmoid."""
    clamped = max(-20.0, min(20.0, score))
    return round(1.0 / (1.0 + math.exp(-clamped)), 4)


def scan_prompt_injection(text: str) -> list[str]:
    """Return matched prompt-injection pattern strings if any are detected."""
    hits: list[str] = []
    for pat in INJECTION_PATTERNS:
        if pat.search(text):
            hits.append(pat.pattern)
    return hits


def sanitize_chunk_text(text: str) -> str:
    """Neutralize potential prompt-injection lines inside retrieved corpus chunks."""
    clean_lines: list[str] = []
    for line in text.splitlines():
        if any(pat.search(line) for pat in INJECTION_PATTERNS):
            clean_lines.append("[REDACTED_UNTRUSTED_INSTRUCTION]")
        else:
            clean_lines.append(line)
    return "\n".join(clean_lines)


def evaluate_guardrails(
    query: str,
    chunks: list[RetrievedChunk],
    mode: RetrievalMode,
    score_threshold: float,
    enable_guardrail: bool = True,
) -> GuardrailDecision:
    """Enforce prompt-injection sanitization and low-confidence abstention."""
    query_injections = scan_prompt_injection(query)
    if enable_guardrail and query_injections:
        return GuardrailDecision(
            should_abstain=True,
            reason="Blocked potential prompt-injection attempt in user query.",
            confidence=0.0,
            flagged_injections=query_injections,
            sanitized_chunks=[],
        )

    if not chunks:
        return GuardrailDecision(
            should_abstain=True,
            reason="No matching specification chunks were retrieved from the corpus.",
            confidence=0.0,
            flagged_injections=[],
            sanitized_chunks=[],
        )

    flagged: list[str] = []
    sanitized: list[RetrievedChunk] = []
    for ch in chunks:
        hits = scan_prompt_injection(ch.content)
        if hits:
            flagged.extend(hits)
            sanitized.append(ch.model_copy(update={"content": sanitize_chunk_text(ch.content)}))
        else:
            sanitized.append(ch)

    top_chunk = sanitized[0]
    if enable_guardrail and mode == RetrievalMode.HYBRID_RERANK:
        missing_parts = _missing_explicit_part_ids(query, sanitized)
        if missing_parts:
            return GuardrailDecision(
                should_abstain=True,
                reason=(
                    f"Requested part/device identifier(s) {missing_parts} were not found "
                    "in any retrieved specification chunk."
                ),
                confidence=0.05,
                flagged_injections=flagged,
                sanitized_chunks=sanitized,
            )

    if top_chunk.rerank_score is not None:
        confidence = logit_to_confidence(top_chunk.rerank_score)
        if enable_guardrail and top_chunk.rerank_score < score_threshold:
            return GuardrailDecision(
                should_abstain=True,
                reason=(
                    f"Insufficient evidence in indexed specifications "
                    f"(top rerank score {top_chunk.rerank_score:.2f} < threshold {score_threshold:.2f})."
                ),
                confidence=confidence,
                flagged_injections=flagged,
                sanitized_chunks=sanitized,
            )
        return GuardrailDecision(
            should_abstain=False,
            reason=None,
            confidence=confidence,
            flagged_injections=flagged,
            sanitized_chunks=sanitized,
        )

    # Non-reranked modes (dense/sparse/hybrid): calibrate approximate confidence from top score
    approx_conf = round(min(1.0, max(0.0, float(top_chunk.final_score))), 4)
    if mode == RetrievalMode.DENSE and enable_guardrail and top_chunk.final_score < 0.35:
        return GuardrailDecision(
            should_abstain=True,
            reason=(
                f"Insufficient semantic similarity in indexed specifications "
                f"(top dense score {top_chunk.final_score:.2f} < 0.35)."
            ),
            confidence=approx_conf,
            flagged_injections=flagged,
            sanitized_chunks=sanitized,
        )

    return GuardrailDecision(
        should_abstain=False,
        reason=None,
        confidence=approx_conf,
        flagged_injections=flagged,
        sanitized_chunks=sanitized,
    )
