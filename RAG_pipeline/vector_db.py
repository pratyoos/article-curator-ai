"""Backward-compatibility facade for FAISS vector database creation."""

from pathlib import Path
from typing import Optional
import numpy as np
from article_curator.retrieval.vector_store import FaissVectorStore
from article_curator.utils.logger import get_logger

logger = get_logger("legacy.vector_db")

_DIR = Path(__file__).parent


def build_and_save_index(
    vectors: Optional[np.ndarray] = None,
    output_path: Optional[Path] = None,
) -> FaissVectorStore:
    """Build a FAISS IndexFlatL2 index from vectors and persist to disk."""
    dest = output_path or (_DIR / "vector_db.index")

    if vectors is None:
        from RAG_pipeline.embeddings import generate_embeddings_for_chunks
        vectors = generate_embeddings_for_chunks()

    dim = vectors.shape[1]
    store = FaissVectorStore.create_l2(dim)
    store.add(vectors)
    store.save(dest)
    logger.info("Vector database saved to %s", dest)
    return store


if __name__ == "__main__":
    build_and_save_index()
    print("Vector database saved successfully")
