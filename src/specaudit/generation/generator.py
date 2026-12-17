"""Grounded answer synthesis with structured citations (Gemini, OpenAI, Ollama, Extractive)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import httpx

from specaudit.models import Citation, RetrievedChunk

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_.][a-zA-Z0-9]+)*")


@dataclass
class GeneratedAnswer:
    """Grounded text answer and verified citations."""

    answer: str
    citations: list[Citation]
    provider_used: str


def _extract_snippet(content: str, query: str, max_chars: int = 240) -> str:
    """Return the most relevant lines from a chunk for display in citations."""
    lines = [ln.strip() for ln in content.splitlines() if ln.strip() and not ln.startswith("[")]
    if not lines:
        return content[:max_chars]
    q_tokens = set(TOKEN_RE.findall(query.lower()))
    scored = sorted(
        lines,
        key=lambda ln: len(q_tokens & set(TOKEN_RE.findall(ln.lower()))),
        reverse=True,
    )
    snippet = " ".join(scored[:2])
    return snippet[: max_chars - 3] + "..." if len(snippet) > max_chars else snippet


def _build_context_block(chunks: list[RetrievedChunk]) -> str:
    sections: list[str] = []
    for ch in chunks:
        sections.append(
            f"### SOURCE chunk_id={ch.chunk_id} | doc={ch.doc_title} | section={ch.section}\n{ch.content}"
        )
    return "\n\n".join(sections)


class AnswerGenerator:
    """Synthesizes answers strictly grounded in retrieved chunks."""

    def __init__(
        self,
        provider: str = "extractive",
        model: str = "gemini-2.5-flash",
        gemini_api_key: str | None = None,
        openai_api_key: str | None = None,
        ollama_base_url: str = "http://localhost:11434/v1",
    ) -> None:
        self.provider = provider
        self.model = model
        self.gemini_api_key = gemini_api_key
        self.openai_api_key = openai_api_key
        self.ollama_base_url = ollama_base_url.rstrip("/")

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer:
        """Generate a cited answer using the configured LLM or deterministic extractive fallback."""
        if not chunks:
            return GeneratedAnswer(
                answer="I cannot find sufficient evidence in the indexed specifications to answer this.",
                citations=[],
                provider_used=self.provider,
            )

        if self.provider == "gemini" and self.gemini_api_key:
            return self._generate_gemini(query, chunks)
        if self.provider == "openai" and self.openai_api_key:
            return self._generate_openai_compat(
                query,
                chunks,
                base_url="https://api.openai.com/v1",
                api_key=self.openai_api_key,
                provider_label="openai",
            )
        if self.provider == "ollama":
            return self._generate_openai_compat(
                query,
                chunks,
                base_url=self.ollama_base_url,
                api_key="ollama",
                provider_label="ollama",
            )
        return self._generate_extractive(query, chunks)

    def _generate_extractive(self, query: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer:
        """Deterministic table-aware synthesis from top retrieved chunks (zero-API mode)."""
        q_tokens = set(TOKEN_RE.findall(query.lower()))
        candidate_lines: list[tuple[float, str, RetrievedChunk]] = []

        for rank_idx, ch in enumerate(chunks[:5]):
            rank_bonus = max(0.0, 1.5 - 0.3 * rank_idx)
            for raw_line in ch.content.splitlines():
                line = raw_line.strip()
                if not line or line.startswith("[") or set(line) <= {"|", "-", ":", " "}:
                    continue
                overlap = len(q_tokens & set(TOKEN_RE.findall(line.lower())))
                has_digits = 1.0 if any(c.isdigit() for c in line) else 0.0
                table_bonus = 1.2 if (line.startswith("|") and has_digits) else 0.0
                score = overlap + table_bonus + 0.5 * has_digits + rank_bonus
                candidate_lines.append((score, line, ch))

        candidate_lines.sort(key=lambda item: item[0], reverse=True)
        selected_bullets: list[str] = []
        cited_chunks: dict[str, RetrievedChunk] = {}
        seen_lines: set[str] = set()

        for _, line, ch in candidate_lines:
            if line in seen_lines:
                continue
            seen_lines.add(line)
            selected_bullets.append(f"- {line} [{ch.doc_title} § {ch.section}]")
            cited_chunks[ch.chunk_id] = ch
            if len(selected_bullets) >= 8:
                break

        if not selected_bullets:
            top = chunks[0]
            selected_bullets.append(f"- {top.content[:260]} [{top.doc_title}]")
            cited_chunks[top.chunk_id] = top

        answer = (
            "Based on the retrieved engineering specifications:\n"
            + "\n".join(selected_bullets)
        )
        citations = [
            Citation(
                chunk_id=ch.chunk_id,
                doc_title=ch.doc_title,
                section=ch.section,
                page=ch.page,
                snippet=_extract_snippet(ch.content, query),
                score=round(ch.final_score, 4),
            )
            for ch in cited_chunks.values()
        ]
        return GeneratedAnswer(answer=answer, citations=citations, provider_used="extractive")

    @staticmethod
    def _system_prompt() -> str:
        return (
            "You are SpecAudit, a strict engineering specification auditor. "
            "Answer the user's question using ONLY the provided SOURCE chunks. "
            "Never invent part numbers, tolerances, or values not explicitly present in the sources. "
            "Return valid JSON with keys: "
            '{"answer": "<concise grounded answer>", "cited_chunk_ids": ["<chunk_id>", ...]}.'
        )

    def _finalize_llm_json(
        self, raw_text: str, query: str, chunks: list[RetrievedChunk], provider_label: str
    ) -> GeneratedAnswer:
        chunk_map = {c.chunk_id: c for c in chunks}
        answer_text = raw_text.strip()
        cited_ids: list[str] = []

        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", answer_text, flags=re.DOTALL).strip()
        try:
            parsed = json.loads(cleaned)
            answer_text = str(parsed.get("answer", answer_text)).strip()
            cited_ids = [cid for cid in parsed.get("cited_chunk_ids", []) if cid in chunk_map]
        except json.JSONDecodeError:
            cited_ids = [c.chunk_id for c in chunks[:2]]

        if not cited_ids:
            cited_ids = [chunks[0].chunk_id]

        citations = [
            Citation(
                chunk_id=cid,
                doc_title=chunk_map[cid].doc_title,
                section=chunk_map[cid].section,
                page=chunk_map[cid].page,
                snippet=_extract_snippet(chunk_map[cid].content, query),
                score=round(chunk_map[cid].final_score, 4),
            )
            for cid in cited_ids
        ]
        return GeneratedAnswer(answer=answer_text, citations=citations, provider_used=provider_label)

    def _generate_gemini(self, query: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.gemini_api_key}"
        )
        prompt = f"{self._system_prompt()}\n\nQUESTION: {query}\n\n{_build_context_block(chunks)}"
        resp = httpx.post(
            url,
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.1,
                    "responseMimeType": "application/json",
                },
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        candidates = resp.json().get("candidates", [])
        text = candidates[0]["content"]["parts"][0]["text"] if candidates else "{}"
        return self._finalize_llm_json(text, query, chunks, f"gemini:{self.model}")

    def _generate_openai_compat(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        base_url: str,
        api_key: str,
        provider_label: str,
    ) -> GeneratedAnswer:
        resp = httpx.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": self.model,
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": self._system_prompt()},
                    {
                        "role": "user",
                        "content": f"QUESTION: {query}\n\n{_build_context_block(chunks)}",
                    },
                ],
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
        return self._finalize_llm_json(text, query, chunks, f"{provider_label}:{self.model}")
