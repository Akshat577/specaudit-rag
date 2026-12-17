"""Section-aware, table-preserving document loader and chunker (pymupdf4llm + pypdf)."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Literal

from pypdf import PdfReader

from specaudit.models import DocumentChunk

# Matches engineering part numbers, fault codes, alloys, and standards (e.g., SCT3080AL, Ti-6Al-4V, Inconel 718)
PART_NUMBER_PATTERN = re.compile(
    r"\b(?:[A-Z]{2,6}(?:[-_][A-Z0-9]{1,6})*[-_]?\d{1,5}[A-Z0-9-]*|[A-Z]+\d+[A-Z]+\d*|Ti-\d+Al-\d+V|Inconel\s*\d+)\b"
)
HEADING_PATTERN = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
BR_TAG_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
BOLD_WRAP_RE = re.compile(r"\*\*(.+?)\*\*")


def extract_part_numbers(text: str) -> list[str]:
    """Extract unique engineering part numbers, alloy grades, and standard IDs."""
    matches = PART_NUMBER_PATTERN.findall(text)
    stopwords = {"COVID", "HTTP", "HTTPS", "JSON", "YAML", "HTML", "UTF8", "SHA256"}
    seen: set[str] = set()
    ordered: list[str] = []
    for m in matches:
        clean = re.sub(r"\s+", " ", m.strip())
        if clean in stopwords or len(clean) < 4:
            continue
        if clean not in seen:
            seen.add(clean)
            ordered.append(clean)
    return ordered[:15]


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split()) * 4 // 3)


BOILERPLATE_LINE_RE = re.compile(
    r"^(?:www\.rohm\.com.*|TSQ\d+.*|\d+/\d+|Datasheet)$",
    re.IGNORECASE,
)


def _clean_markdown_artifacts(text: str) -> str:
    """Normalize Unicode math digits/ligatures (NFKC), strip boilerplate footers & OCR comments."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = HTML_COMMENT_RE.sub("", cleaned)
    cleaned = BR_TAG_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("<mark>", "").replace("</mark>", "")
    filtered_lines = [
        ln for ln in cleaned.splitlines() if not BOILERPLATE_LINE_RE.match(ln.strip())
    ]
    return "\n".join(filtered_lines)


def _split_markdown_blocks(section_text: str) -> list[tuple[str, bool]]:
    """Split section text into coherent blocks while keeping Markdown tables intact."""
    lines = section_text.splitlines()
    blocks: list[tuple[str, bool]] = []
    buf: list[str] = []
    in_table = False
    in_code = False

    def flush(is_tbl: bool) -> None:
        nonlocal buf
        joined = "\n".join(buf).strip()
        if joined:
            blocks.append((joined, is_tbl))
        buf = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            buf.append(line)
            if not in_code:
                flush(False)
            continue

        if in_code:
            buf.append(line)
            continue

        is_table_line = stripped.startswith("|") and "|" in stripped[1:]
        if is_table_line:
            if not in_table and buf:
                flush(False)
            in_table = True
            buf.append(line)
        else:
            if in_table:
                flush(True)
                in_table = False
            if stripped == "":
                if buf:
                    flush(False)
            else:
                buf.append(line)

    if buf:
        flush(in_table)
    return blocks


def chunk_markdown_document(
    text: str,
    doc_id: str,
    doc_title: str,
    source_path: str,
    page: int = 1,
    starting_chunk_idx: int = 0,
    max_words: int = 240,
    overlap_words: int = 35,
) -> list[DocumentChunk]:
    """Chunk a Markdown technical spec preserving sections, parent context, and tables."""
    lines = _clean_markdown_artifacts(text).splitlines()
    sections: list[tuple[str, str, list[str]]] = []
    heading_stack: dict[int, str] = {}
    current_section = f"Page {page}" if page > 1 else "Overview"
    current_parent = doc_title
    current_lines: list[str] = []

    for line in lines:
        m = HEADING_PATTERN.match(line)
        if m:
            if current_lines and "\n".join(current_lines).strip():
                sections.append((current_section, current_parent, current_lines))
            level = len(m.group(1))
            title = BOLD_WRAP_RE.sub(r"\1", m.group(2).strip())
            heading_stack[level] = title
            for deeper in [k for k in heading_stack if k > level]:
                del heading_stack[deeper]
            current_section = title
            current_parent = " > ".join(heading_stack[k] for k in sorted(heading_stack))
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines and "\n".join(current_lines).strip():
        sections.append((current_section, current_parent, current_lines))

    chunks: list[DocumentChunk] = []
    chunk_idx = starting_chunk_idx

    for section_name, parent_ctx, sec_lines in sections:
        blocks = _split_markdown_blocks("\n".join(sec_lines))
        if not blocks:
            continue

        grouped: list[tuple[str, bool]] = []
        cur_parts: list[str] = []
        cur_words = 0
        cur_has_table = False

        for block_text, is_table in blocks:
            block_words = len(block_text.split())
            if is_table:
                if cur_parts and cur_words + block_words <= max_words + 120:
                    cur_parts.append(block_text)
                    cur_words += block_words
                    cur_has_table = True
                    grouped.append(("\n\n".join(cur_parts), True))
                    cur_parts, cur_words, cur_has_table = [], 0, False
                else:
                    if cur_parts:
                        grouped.append(("\n\n".join(cur_parts), cur_has_table))
                        cur_parts, cur_words, cur_has_table = [], 0, False
                    grouped.append((block_text, True))
                continue

            if cur_parts and cur_words + block_words > max_words:
                grouped.append(("\n\n".join(cur_parts), cur_has_table))
                prev_words = " ".join(cur_parts).split()
                tail = " ".join(prev_words[-overlap_words:]) if overlap_words > 0 else ""
                cur_parts = [tail, block_text] if tail else [block_text]
                cur_words = len(" ".join(cur_parts).split())
                cur_has_table = False
            else:
                cur_parts.append(block_text)
                cur_words += block_words

        if cur_parts:
            grouped.append(("\n\n".join(cur_parts), cur_has_table))

        for content, has_table in grouped:
            if not has_table and len(content.split()) < 10:
                continue
            enriched = f"[{doc_title} | Page {page} | {parent_ctx}]\n{content}"
            part_nums = extract_part_numbers(enriched)
            digest = hashlib.sha1(f"{doc_id}:p{page}:{chunk_idx}:{content[:80]}".encode()).hexdigest()[:12]
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}__p{page}_{chunk_idx:03d}_{digest}",
                    doc_id=doc_id,
                    doc_title=doc_title,
                    source_path=source_path,
                    section=section_name,
                    parent_context=parent_ctx,
                    page=page,
                    chunk_index=chunk_idx,
                    content=enriched,
                    part_numbers=part_nums,
                    has_table=has_table,
                    token_estimate=_estimate_tokens(enriched),
                    metadata={
                        "doc_id": doc_id,
                        "page": page,
                        "section": section_name,
                        "has_table": has_table,
                        "part_numbers": part_nums,
                    },
                )
            )
            chunk_idx += 1

    return chunks


def _chunk_pdf_pypdf(
    file_path: Path,
    doc_id: str,
    doc_title: str,
    max_words: int = 240,
    overlap_words: int = 35,
) -> list[DocumentChunk]:
    """Baseline plain-text PDF extractor using pypdf."""
    reader = PdfReader(str(file_path))
    chunks: list[DocumentChunk] = []
    chunk_idx = 0

    for page_num, page in enumerate(reader.pages, start=1):
        raw = (page.extract_text() or "").strip()
        if not raw:
            continue
        words = raw.split()
        step = max(1, max_words - overlap_words)
        for start in range(0, len(words), step):
            slice_words = words[start : start + max_words]
            if not slice_words:
                break
            body = " ".join(slice_words)
            enriched = f"[{doc_title} | Page {page_num}]\n{body}"
            part_nums = extract_part_numbers(enriched)
            digest = hashlib.sha1(f"{doc_id}:p{page_num}:{chunk_idx}".encode()).hexdigest()[:12]
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}__p{page_num}_{chunk_idx:03d}_{digest}",
                    doc_id=doc_id,
                    doc_title=doc_title,
                    source_path=str(file_path),
                    section=f"Page {page_num}",
                    parent_context=f"{doc_title} > Page {page_num}",
                    page=page_num,
                    chunk_index=chunk_idx,
                    content=enriched,
                    part_numbers=part_nums,
                    has_table="|" in body or "\t" in body,
                    token_estimate=_estimate_tokens(enriched),
                    metadata={
                        "doc_id": doc_id,
                        "page": page_num,
                        "part_numbers": part_nums,
                    },
                )
            )
            chunk_idx += 1
            if start + max_words >= len(words):
                break
    return chunks


def _chunk_pdf_pymupdf4llm(
    file_path: Path,
    doc_id: str,
    doc_title: str,
    max_words: int = 240,
    overlap_words: int = 35,
) -> list[DocumentChunk]:
    """Table-aware Markdown PDF extraction using pymupdf4llm."""
    import pymupdf4llm

    pages = pymupdf4llm.to_markdown(str(file_path), page_chunks=True, use_ocr=False)
    chunks: list[DocumentChunk] = []
    chunk_idx = 0

    for page_num, page_obj in enumerate(pages, start=1):
        md_text = (page_obj.get("text") or "").strip()
        if not md_text:
            continue
        if page_num == 1:
            for line in md_text.splitlines():
                if m := HEADING_PATTERN.match(line):
                    candidate = BOLD_WRAP_RE.sub(r"\1", m.group(2).strip())
                    if len(candidate) > 3 and candidate.lower() not in {"abstract", "introduction"}:
                        doc_title = candidate
                        break
        page_chunks = chunk_markdown_document(
            text=md_text,
            doc_id=doc_id,
            doc_title=doc_title,
            source_path=str(file_path),
            page=page_num,
            starting_chunk_idx=chunk_idx,
            max_words=max_words,
            overlap_words=overlap_words,
        )
        chunks.extend(page_chunks)
        chunk_idx += len(page_chunks)

    return chunks


def chunk_pdf_document(
    file_path: Path,
    doc_id: str,
    doc_title: str,
    parser: Literal["pymupdf4llm", "pypdf"] = "pymupdf4llm",
    max_words: int = 240,
    overlap_words: int = 35,
) -> list[DocumentChunk]:
    """Extract and chunk a PDF using either pymupdf4llm (table-aware) or pypdf (baseline)."""
    if parser == "pypdf":
        return _chunk_pdf_pypdf(
            file_path=file_path,
            doc_id=doc_id,
            doc_title=doc_title,
            max_words=max_words,
            overlap_words=overlap_words,
        )
    return _chunk_pdf_pymupdf4llm(
        file_path=file_path,
        doc_id=doc_id,
        doc_title=doc_title,
        max_words=max_words,
        overlap_words=overlap_words,
    )


def load_and_chunk_path(
    path: Path,
    pdf_parser: Literal["pymupdf4llm", "pypdf"] = "pymupdf4llm",
) -> list[DocumentChunk]:
    """Load a single file (.md, .txt, .pdf) or recursively load a directory."""
    if path.is_dir():
        all_chunks: list[DocumentChunk] = []
        for file_path in sorted(path.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in {".md", ".txt", ".pdf"}:
                all_chunks.extend(load_and_chunk_path(file_path, pdf_parser=pdf_parser))
        return all_chunks

    doc_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", path.stem).lower()
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        title = path.stem.replace("_", " ").replace("-", " ").title()
        return chunk_pdf_document(path, doc_id=doc_id, doc_title=title, parser=pdf_parser)

    text = path.read_text(encoding="utf-8")
    first_heading = next(
        (m.group(2).strip() for line in text.splitlines() if (m := HEADING_PATTERN.match(line))),
        path.stem.replace("_", " ").replace("-", " ").title(),
    )
    return chunk_markdown_document(
        text=text,
        doc_id=doc_id,
        doc_title=first_heading,
        source_path=str(path),
    )
