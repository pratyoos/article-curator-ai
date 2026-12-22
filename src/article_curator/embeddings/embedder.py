"""Vector embedding generation with support for INSTRUCTOR and HuggingFace models."""

from abc import ABC, abstractmethod
from typing import List, Optional, Union
import numpy as np
from article_curator.config.settings import settings
from article_curator.utils.device import get_optimal_device
from article_curator.utils.logger import get_logger

logger = get_logger("embeddings.embedder")


class BaseEmbedder(ABC):
    """Abstract interface for text embedding generation."""

    @abstractmethod
    def encode_documents(self, texts: List[str], batch_size: Optional[int] = None) -> np.ndarray:
        """Encode a list of document texts into an embedding matrix."""

    @abstractmethod
    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a 1D embedding vector."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the vector dimensionality of generated embeddings."""


class InstructorEmbedder(BaseEmbedder):
    """Embedding generator powered by INSTRUCTOR model."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        document_instruction: Optional[str] = None,
        query_instruction: Optional[str] = None,
    ) -> None:
        self.model_name = model_name or settings.embedding.model_name
        self.device = get_optimal_device(device or settings.embedding.device)
        self.doc_instruction = (
            document_instruction or settings.embedding.document_instruction
        )
        self.query_instruction = (
            query_instruction or settings.embedding.query_instruction
        )

        logger.info(
            "Initializing InstructorEmbedder (model=%s, device=%s)",
            self.model_name,
            self.device,
        )

        from InstructorEmbedding import INSTRUCTOR
        import torch

        self.model = INSTRUCTOR(self.model_name)
        if self.device in {"cuda", "mps"} and torch.cuda.is_available():
            try:
                self.model.to(self.device)
            except Exception as exc:
                logger.debug("Could not transfer Instructor model to %s: %s", self.device, exc)

        self._dimension: Optional[int] = None

    @property
    def dimension(self) -> int:
        """Return the vector dimension, caching the result from a test encoding."""
        if self._dimension is None:
            sample = self.encode_query("test")
            self._dimension = int(sample.shape[0])
        return self._dimension

    def encode_documents(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        """Encode a collection of documents using document retrieval instruction.

        Args:
            texts: List of text strings to embed.
            batch_size: Optional batch size override.

        Returns:
            2D numpy array of shape (N, dimension) in float32.
        """
        bs = batch_size or settings.embedding.batch_size
        logger.info("Encoding %d documents in batches of %d", len(texts), bs)

        all_embeddings: List[np.ndarray] = []
        for i in range(0, len(texts), bs):
            batch_texts = texts[i : i + bs]
            pairs = [[self.doc_instruction, text] for text in batch_texts]
            batch_emb = self.model.encode(pairs)
            all_embeddings.append(np.array(batch_emb))

        if not all_embeddings:
            return np.empty((0, self.dimension), dtype=np.float32)

        stacked = np.vstack(all_embeddings).astype(np.float32)
        if self._dimension is None and stacked.shape[0] > 0:
            self._dimension = stacked.shape[1]
        return stacked

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a query string using query retrieval instruction.

        Args:
            query: User query string.

        Returns:
            1D numpy array of shape (dimension,) in float32.
        """
        pairs = [[self.query_instruction, query]]
        embedding = self.model.encode(pairs)[0]
        vec = np.array(embedding, dtype=np.float32)
        if self._dimension is None:
            self._dimension = vec.shape[0]
        return vec


class MockEmbedder(BaseEmbedder):
    """Deterministic mock embedder for lightning-fast testing and offline smoke verification."""

    def __init__(self, dimension: int = 768) -> None:
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    def encode_documents(
        self,
        texts: List[str],
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)

        # Deterministic vector based on string hash
        rows = []
        for text in texts:
            seed = sum(ord(c) for c in text[:50]) % 1000
            np.random.seed(seed)
            rows.append(np.random.randn(self._dim).astype(np.float32))
        return np.vstack(rows)

    def encode_query(self, query: str) -> np.ndarray:
        seed = sum(ord(c) for c in query[:50]) % 1000
        np.random.seed(seed)
        return np.random.randn(self._dim).astype(np.float32)


def get_embedder(
    use_mock: bool = False,
    model_name: Optional[str] = None,
    device: Optional[str] = None,
) -> BaseEmbedder:
    """Factory helper to obtain an embedder instance.

    Args:
        use_mock: If True, returns a MockEmbedder.
        model_name: Optional model identifier.
        device: Optional device preference.

    Returns:
        Instance conforming to BaseEmbedder.
    """
    if use_mock:
        return MockEmbedder()
    try:
        return InstructorEmbedder(model_name=model_name, device=device)
    except Exception as exc:
        logger.warning(
            "Failed to load InstructorEmbedder (%s). Falling back to MockEmbedder.", exc
        )
        return MockEmbedder()

