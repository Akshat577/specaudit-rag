"""Unit tests for section-aware, table-preserving chunking."""

from pathlib import Path

from specaudit.ingestion.chunker import (
    chunk_markdown_document,
    extract_part_numbers,
    load_and_chunk_path,
)


def test_extract_part_numbers_finds_ids_and_fault_codes() -> None:
    text = "Compare SCT3080AL against LFP-48V-100AH fault FLT-104 and TIM-BN-450."
    parts = extract_part_numbers(text)
    assert "SCT3080AL" in parts
    assert "LFP-48V-100AH" in parts
    assert "FLT-104" in parts
    assert "TIM-BN-450" in parts


def test_table_is_never_split_across_chunks() -> None:
    md = """# Power Module Spec

## Ratings Table
Introductory line before table.

| Param | SCT3080AL | SCT3040KL |
| :--- | :--- | :--- |
| V_DSS | 1200 V | 1200 V |
| R_DS(on) | 80 mOhm | 40 mOhm |
| R_th(j-c) | 0.70 C/W | 0.44 C/W |
"""
    chunks = chunk_markdown_document(
        text=md,
        doc_id="test_doc",
        doc_title="Power Module Spec",
        source_path="test.md",
        max_words=15,
    )
    table_chunks = [c for c in chunks if c.has_table]
    assert len(table_chunks) == 1
    assert "| R_DS(on) | 80 mOhm | 40 mOhm |" in table_chunks[0].content
    assert "| R_th(j-c) | 0.70 C/W | 0.44 C/W |" in table_chunks[0].content


def test_load_sample_corpus_extracts_all_six_docs() -> None:
    corpus_dir = Path(__file__).resolve().parents[1] / "data" / "corpus"
    chunks = load_and_chunk_path(corpus_dir)
    doc_ids = {c.doc_id for c in chunks}
    assert len(doc_ids) == 6
    assert len(chunks) >= 12
