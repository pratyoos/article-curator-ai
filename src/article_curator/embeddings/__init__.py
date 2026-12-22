"""Embeddings module for document and query vectorization."""

from article_curator.embeddings.embedder import (
    BaseEmbedder,
    InstructorEmbedder,
    MockEmbedder,
    get_embedder,
)

__all__ = [
    "BaseEmbedder",
    "InstructorEmbedder",
    "MockEmbedder",
    "get_embedder",
]

