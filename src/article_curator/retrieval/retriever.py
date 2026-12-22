"""Retriever module orchestrating vector similarity search over chunk corpora."""

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from article_curator.config.settings import settings
from article_curator.embeddings.embedder import BaseEmbedder
from article_curator.retrieval.vector_store import FaissVectorStore
from article_curator.utils.logger import get_logger
from article_curator.utils.serialization import extract_chunk_payload

logger = get_logger("retrieval.retriever")


@dataclass
class RetrievedChunk:
    """A single retrieved context chunk with ranking metrics and metadata."""

    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    distance: float = 0.0
    score: float = 0.0
    index: int = -1

    @property
    def page_content(self) -> str:
        """Alias for content providing LangChain document compatibility."""
        return self.content

    @property
    def title(self) -> str:
        """Title of the originating article."""
        return self.metadata.get("title") or self.metadata.get("parent_title") or "Untitled"

    @property
    def url(self) -> str:
        """URL of the originating article."""
        return self.metadata.get("url") or self.metadata.get("parent_url") or ""

    @property
    def source(self) -> str:
        """Source category of the originating article."""
        return self.metadata.get("source") or self.metadata.get("filename") or "Unknown"

    def preview(self, max_length: int = 200) -> str:
        """Truncated preview of the chunk content."""
        if len(self.content) <= max_length:
            return self.content
        return self.content[:max_length].rstrip() + "..."


class Retriever:
    """High-level semantic search retriever over chunked documents."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        vector_store: FaissVectorStore,
        chunks: List[Any],
        default_top_k: Optional[int] = None,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.chunks = chunks
        self.default_top_k = default_top_k or settings.retrieval.default_top_k

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievedChunk]:
        """Retrieve the most relevant chunks for a user query.

        Args:
            query: The user search query or question.
            top_k: Optional count of chunks to return.

        Returns:
            List of RetrievedChunk instances sorted by similarity.
        """
        stripped_query = query.strip()
        if not stripped_query:
            logger.warning("Empty query passed to retriever.")
            return []

        k = top_k if top_k is not None else self.default_top_k
        k = max(settings.retrieval.min_top_k, min(k, settings.retrieval.max_top_k))

        if not self.chunks or self.vector_store.total_vectors == 0:
            logger.warning("Retriever called with empty chunks or vector store.")
            return []

        # Encode query to vector
        query_vector = self.embedder.encode_query(stripped_query)

        # Search FAISS index
        distances, indices = self.vector_store.search(query_vector, top_k=k)

        if distances.shape[1] == 0:
            logger.info("Search returned zero matches.")
            return []

        results: List[RetrievedChunk] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue

            chunk_obj = self.chunks[idx]
            payload = extract_chunk_payload(chunk_obj)
            content = payload.get("page_content", "")
            meta = payload.get("metadata", {})

            # Compute normalized similarity score from L2 distance
            # Closer to 1.0 means higher similarity
            distance_val = float(dist)
            score = 1.0 / (1.0 + distance_val)

            results.append(
                RetrievedChunk(
                    content=content,
                    metadata=meta,
                    distance=distance_val,
                    score=score,
                    index=int(idx),
                )
            )

        logger.info("Retrieved %d chunks for query: %r", len(results), stripped_query[:50])
        return results
