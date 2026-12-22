"""Retrieval module for vector search and chunk retrieval."""

from article_curator.retrieval.retriever import RetrievedChunk, Retriever
from article_curator.retrieval.vector_store import (
    FaissVectorStore,
    IndexNotFoundError,
    VectorStoreError,
    find_local_file,
    resolve_vector_asset,
)

__all__ = [
    "FaissVectorStore",
    "IndexNotFoundError",
    "VectorStoreError",
    "find_local_file",
    "resolve_vector_asset",
    "RetrievedChunk",
    "Retriever",
]

