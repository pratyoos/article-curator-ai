"""Configuration management for Article Curator AI."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


def load_env_file(dotenv_path: Optional[Path] = None) -> None:
    """Load key-value pairs from a .env file into os.environ without overwriting existing vars.

    Args:
        dotenv_path: Optional path to .env file. If omitted, searches in current and parent directories.
    """
    candidates = []
    if dotenv_path:
        candidates.append(dotenv_path)
    else:
        current = Path.cwd()
        candidates.extend([
            current / ".env",
            current.parent / ".env",
            Path(__file__).resolve().parents[3] / ".env",
        ])

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            try:
                for line in candidate.read_text(encoding="utf-8").splitlines():
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#") or "=" not in stripped:
                        continue
                    key, val = stripped.split("=", 1)
                    key = key.strip()
                    val = val.strip().strip('"').strip("'")
                    os.environ.setdefault(key, val)
                break
            except Exception:
                continue


def _get_str(key: str, default: str, aliases: tuple = ()) -> str:
    for k in (key, *aliases):
        v = os.getenv(k)
        if v is not None and v != "":
            return v
    return default


def _get_int(key: str, default: int, aliases: tuple = ()) -> int:
    for k in (key, *aliases):
        v = os.getenv(k)
        if v is not None and v != "":
            try:
                return int(v)
            except ValueError:
                pass
    return default


def _get_float(key: str, default: float, aliases: tuple = ()) -> float:
    for k in (key, *aliases):
        v = os.getenv(k)
        if v is not None and v != "":
            try:
                return float(v)
            except ValueError:
                pass
    return default


def _get_bool(key: str, default: bool, aliases: tuple = ()) -> bool:
    for k in (key, *aliases):
        v = os.getenv(k)
        if v is not None and v != "":
            normalized = v.strip().lower()
            if normalized in {"1", "true", "yes", "on"}:
                return True
            if normalized in {"0", "false", "no", "off"}:
                return False
    return default


# Preload environment variables from .env if present
load_env_file()


@dataclass
class IngestionSettings:
    """Settings for raw document ingestion and preprocessing."""

    raw_data_dir: str = field(
        default_factory=lambda: _get_str("RAW_DATA_DIR", "webcontents")
    )
    cleaned_data_dir: str = field(
        default_factory=lambda: _get_str("CLEANED_DATA_DIR", "RAG_pipeline")
    )
    min_article_length: int = field(
        default_factory=lambda: _get_int("MIN_ARTICLE_LENGTH", 100)
    )


@dataclass
class ChunkingSettings:
    """Settings for document chunking."""

    chunk_size: int = field(
        default_factory=lambda: _get_int("CHUNK_SIZE", 500)
    )
    chunk_overlap: int = field(
        default_factory=lambda: _get_int("CHUNK_OVERLAP", 100)
    )


@dataclass
class EmbeddingSettings:
    """Settings for vector embedding models."""

    model_name: str = field(
        default_factory=lambda: _get_str(
            "EMBEDDING_MODEL_ID",
            "hkunlp/instructor-base",
            aliases=("EMBEDDING_MODEL",),
        )
    )
    batch_size: int = field(
        default_factory=lambda: _get_int("EMBEDDING_BATCH_SIZE", 256)
    )
    device: str = field(
        default_factory=lambda: _get_str("EMBEDDING_DEVICE", "auto")
    )
    document_instruction: str = field(
        default_factory=lambda: _get_str(
            "DOCUMENT_INSTRUCTION",
            "Represent the information for retrieval",
        )
    )
    query_instruction: str = field(
        default_factory=lambda: _get_str(
            "RETRIEVAL_INSTRUCTION",
            "Represent the question for retrieving relevant documents",
            aliases=("QUERY_INSTRUCTION",),
        )
    )


@dataclass
class VectorDBSettings:
    """Settings for FAISS vector storage."""

    vector_db_file: str = field(
        default_factory=lambda: _get_str(
            "VECTOR_DB_FILE",
            "vector_db.index",
            aliases=("VECTOR_STORE_PATH",),
        )
    )
    chunks_file: str = field(
        default_factory=lambda: _get_str("CHUNKS_FILE", "chunks.pkl")
    )
    models_dir: str = field(
        default_factory=lambda: _get_str("MODELS_DIR", "Models")
    )
    hf_assets_repo_id: str = field(
        default_factory=lambda: _get_str("HF_ASSETS_REPO_ID", "Pujan-Dev/faiss_emb")
    )
    hf_assets_subdir: str = field(
        default_factory=lambda: _get_str("HF_ASSETS_SUBDIR", "")
    )
    allow_hf_assets_download: bool = field(
        default_factory=lambda: _get_bool("ALLOW_HF_ASSETS_DOWNLOAD", True)
    )


@dataclass
class GenerationSettings:
    """Settings for LLM text generation."""

    model_id: str = field(
        default_factory=lambda: _get_str(
            "MODEL_ID",
            "Qwen/Qwen2.5-1.5B-Instruct",
            aliases=("MODEL_NAME", "LLM_MODEL"),
        )
    )
    device: str = field(
        default_factory=lambda: _get_str("LLM_DEVICE", "auto")
    )
    max_context_tokens: int = field(
        default_factory=lambda: _get_int("MAX_CONTEXT_TOKENS", 2048)
    )
    max_new_tokens: int = field(
        default_factory=lambda: _get_int("MAX_NEW_TOKENS", 220)
    )
    max_chars_per_chunk: int = field(
        default_factory=lambda: _get_int("MAX_CHARS_PER_CHUNK", 1400)
    )
    do_sample: bool = field(
        default_factory=lambda: _get_bool("DO_SAMPLE", False)
    )
    temperature: float = field(
        default_factory=lambda: _get_float("TEMPERATURE", 0.3)
    )
    repetition_penalty: float = field(
        default_factory=lambda: _get_float("REPETITION_PENALTY", 1.3)
    )


@dataclass
class RetrievalSettings:
    """Settings for similarity search retrieval."""

    default_top_k: int = field(
        default_factory=lambda: _get_int("DEFAULT_TOP_K", 3)
    )
    min_top_k: int = field(
        default_factory=lambda: _get_int("MIN_TOP_K", 1)
    )
    max_top_k: int = field(
        default_factory=lambda: _get_int("MAX_TOP_K", 10)
    )


@dataclass
class ServerSettings:
    """Settings for API server."""

    app_title: str = field(
        default_factory=lambda: _get_str("APP_TITLE", "Article Curator AI - RAG API")
    )
    host: str = field(
        default_factory=lambda: _get_str("HOST", "0.0.0.0", aliases=("API_HOST",))
    )
    port: int = field(
        default_factory=lambda: _get_int("PORT", 8000, aliases=("API_PORT",))
    )
    log_level: str = field(
        default_factory=lambda: _get_str("LOG_LEVEL", "INFO")
    )


@dataclass
class Settings:
    """Master application configuration coordinating all RAG components."""

    ingestion: IngestionSettings = field(default_factory=IngestionSettings)
    chunking: ChunkingSettings = field(default_factory=ChunkingSettings)
    embedding: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    vector_db: VectorDBSettings = field(default_factory=VectorDBSettings)
    generation: GenerationSettings = field(default_factory=GenerationSettings)
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)
    server: ServerSettings = field(default_factory=ServerSettings)

    base_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[3]
    )

    @property
    def data_search_roots(self) -> List[Path]:
        """Candidate filesystem roots for locating index and chunk artifacts."""
        models_path = Path(self.vector_db.models_dir)
        return [
            self.base_dir / models_path,
            self.base_dir,
            self.base_dir / "data",
            self.base_dir / "backend" / models_path,
            self.base_dir / "backend",
            self.base_dir / "RAG_pipeline" / models_path,
            self.base_dir / "RAG_pipeline",
        ]


# Global singleton settings instance
settings = Settings()

