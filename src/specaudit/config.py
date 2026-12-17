"""Configuration management using Pydantic Settings."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "SpecAudit RAG"
    app_env: str = "development"
    log_level: str = "INFO"

    # Qdrant configuration
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_path: str = "./data/qdrant_db"
    qdrant_collection: str = "specaudit_chunks"

    # Embedding & Reranking models
    embedding_provider: Literal["fastembed", "openai", "hash"] = "fastembed"
    dense_model_name: str = "BAAI/bge-small-en-v1.5"
    reranker_provider: Literal["fastembed", "cohere", "lexical"] = "fastembed"
    reranker_model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    cohere_api_key: str | None = None

    # Retrieval & Guardrail thresholds
    top_k_dense: int = Field(default=20, ge=1, le=100)
    top_k_sparse: int = Field(default=20, ge=1, le=100)
    top_k_fused: int = Field(default=20, ge=1, le=100)
    top_k_rerank: int = Field(default=5, ge=1, le=30)
    rerank_score_threshold: float = -2.5

    # LLM Generation provider
    llm_provider: Literal["extractive", "gemini", "openai", "ollama"] = "extractive"
    llm_model: str = "gemini-2.5-flash"
    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434/v1"

    # Observability
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    trace_log_path: str = "./data/traces/traces.jsonl"

    # Corpus, parser & eval paths
    pdf_parser: Literal["pymupdf4llm", "pypdf"] = "pymupdf4llm"
    corpus_dir: str = "./data/corpus"
    golden_dataset_path: str = "./data/eval/test_dataset.json"
    dev_dataset_path: str = "./data/eval/dev_dataset.json"
    test_dataset_path: str = "./data/eval/test_dataset.json"
    reports_dir: str = "./reports"

    def ensure_dirs(self) -> None:
        """Create required local directories if missing."""
        for p in [
            Path(self.qdrant_path),
            Path(self.trace_log_path).parent,
            Path(self.corpus_dir),
            Path(self.reports_dir),
        ]:
            p.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return a cached or fresh Settings instance."""
    settings = Settings()
    settings.ensure_dirs()
    return settings
