"""Backward-compatibility facade for embedding generation."""

from pathlib import Path
from typing import List, Optional
import numpy as np
from article_curator.config.settings import settings
from article_curator.embeddings.embedder import get_embedder
from article_curator.utils.logger import get_logger
from article_curator.utils.serialization import safe_load_pickle

logger = get_logger("legacy.embeddings")

_DIR = Path(__file__).parent


def generate_embeddings_for_chunks(chunks_path: Optional[Path] = None) -> np.ndarray:
    """Generate vector embeddings for all document chunks."""
    path = chunks_path or (_DIR / "chunks.pkl")
    chunks = safe_load_pickle(path)

    embedder = get_embedder()
    texts = [c.page_content if hasattr(c, "page_content") else str(c) for c in chunks]
    return embedder.encode_documents(texts)


class _LazyEmbeddings:
    def __init__(self) -> None:
        self._embs: Optional[np.ndarray] = None

    def _ensure(self) -> np.ndarray:
        if self._embs is None:
            self._embs = generate_embeddings_for_chunks()
        return self._embs

    def __len__(self) -> int:
        return len(self._ensure())

    def __getitem__(self, idx):
        return self._ensure()[idx]


embeddings = _LazyEmbeddings()

if __name__ == "__main__":
    embs = generate_embeddings_for_chunks()
    print("Number of embeddings generated:", len(embs))
