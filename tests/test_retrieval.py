"""Unit tests for vector storage and retrieval."""

import unittest
import numpy as np
from article_curator.embeddings.embedder import MockEmbedder
from article_curator.ingestion.document_loader import ArticleDocument
from article_curator.retrieval.retriever import RetrievedChunk, Retriever
from article_curator.retrieval.vector_store import (
    FaissVectorStore,
    VectorStoreError,
)


class TestRetrieval(unittest.TestCase):
    """Test suite for vector storage and chunk retrieval."""

    def setUp(self) -> None:
        self.dimension = 64
        self.vector_store = FaissVectorStore.create_l2(self.dimension)
        self.embedder = MockEmbedder(dimension=self.dimension)

    def test_add_and_search_vectors(self) -> None:
        np.random.seed(42)
        vectors = np.random.randn(10, self.dimension).astype(np.float32)
        self.vector_store.add(vectors)
        self.assertEqual(self.vector_store.total_vectors, 10)

        query_vec = vectors[3]  # Exact match for index 3
        distances, indices = self.vector_store.search(query_vec, top_k=3)

        self.assertEqual(distances.shape, (1, 3))
        self.assertEqual(indices.shape, (1, 3))
        # Exact match should be first returned result with near-zero distance
        self.assertEqual(indices[0][0], 3)
        self.assertAlmostEqual(float(distances[0][0]), 0.0, places=4)

    def test_dimension_mismatch_raises_error(self) -> None:
        bad_vectors = np.random.randn(5, self.dimension + 10).astype(np.float32)
        with self.assertRaises(VectorStoreError):
            self.vector_store.add(bad_vectors)

    def test_retriever_orchestration(self) -> None:
        # Create test chunks
        chunks = [
            ArticleDocument(
                page_content=f"Article content chunk number {i} talking about topic {i}.",
                metadata={"title": f"Article {i}", "url": f"https://example.com/{i}", "source": "science"},
            )
            for i in range(8)
        ]

        texts = [c.page_content for c in chunks]
        embeddings = self.embedder.encode_documents(texts)
        self.vector_store.add(embeddings)

        retriever = Retriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
            chunks=chunks,
            default_top_k=3,
        )

        results = retriever.retrieve("topic 2", top_k=3)
        self.assertEqual(len(results), 3)

        for res in results:
            self.assertIsInstance(res, RetrievedChunk)
            self.assertTrue(0.0 <= res.score <= 1.0)
            self.assertTrue(res.title.startswith("Article"))
            self.assertTrue(len(res.preview()) > 0)

    def test_empty_query_returns_empty_list(self) -> None:
        retriever = Retriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
            chunks=[],
        )
        self.assertEqual(retriever.retrieve("   "), [])

    def test_top_k_clamping(self) -> None:
        chunks = [
            ArticleDocument(
                page_content=f"Chunk {i}",
                metadata={"title": f"Doc {i}"},
            )
            for i in range(15)
        ]
        self.vector_store.add(self.embedder.encode_documents([c.page_content for c in chunks]))
        retriever = Retriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
            chunks=chunks,
        )
        # Request k=100 (should clamp to max_top_k=10)
        results = retriever.retrieve("query", top_k=100)
        self.assertLessEqual(len(results), 10)

    def test_compat_unpickler_fallback(self) -> None:
        import pickle
        import tempfile
        from pathlib import Path
        from article_curator.utils.serialization import safe_load_pickle

        with tempfile.TemporaryDirectory() as tmpdir:
            sample_pkl = Path(tmpdir) / "test.pkl"
            with sample_pkl.open("wb") as f:
                pickle.dump([{"page_content": "test content", "metadata": {"title": "Sample"}}], f)

            loaded = safe_load_pickle(sample_pkl)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["page_content"], "test content")


if __name__ == "__main__":
    unittest.main()
