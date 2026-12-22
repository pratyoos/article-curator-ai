"""Unit tests for evaluation metrics and benchmark runner."""

import unittest
from article_curator.evaluation.evaluator import (
    EvaluationMetrics,
    EvaluationSample,
    RAGEvaluator,
    compute_hit_rate,
    compute_reciprocal_rank,
)
from article_curator.retrieval.retriever import RetrievedChunk


class TestEvaluation(unittest.TestCase):
    """Test suite for RAG evaluation metrics."""

    def setUp(self) -> None:
        self.chunks = [
            RetrievedChunk(
                content="The Roman Empire reached its greatest extent under Trajan.",
                metadata={"title": "Roman History", "url": "https://wiki.org/rome", "source": "history"},
            ),
            RetrievedChunk(
                content="Thermodynamics is a branch of physics dealing with heat and temperature.",
                metadata={"title": "Thermodynamics", "url": "https://wiki.org/thermo", "source": "physics"},
            ),
        ]

    def test_compute_hit_rate_keyword(self) -> None:
        sample = EvaluationSample(query="Rome", expected_keywords=["Trajan"])
        self.assertTrue(compute_hit_rate(self.chunks, sample))

        miss_sample = EvaluationSample(query="Astronomy", expected_keywords=["Supernova"])
        self.assertFalse(compute_hit_rate(self.chunks, miss_sample))

    def test_compute_hit_rate_url(self) -> None:
        sample = EvaluationSample(query="Heat", expected_urls=["https://wiki.org/thermo"])
        self.assertTrue(compute_hit_rate(self.chunks, sample))

    def test_compute_reciprocal_rank(self) -> None:
        # First position match -> RR = 1.0
        sample_first = EvaluationSample(query="Rome", expected_keywords=["Trajan"])
        self.assertAlmostEqual(compute_reciprocal_rank(self.chunks, sample_first), 1.0)

        # Second position match -> RR = 0.5
        sample_second = EvaluationSample(query="Heat", expected_keywords=["temperature"])
        self.assertAlmostEqual(compute_reciprocal_rank(self.chunks, sample_second), 0.5)

        # No match -> RR = 0.0
        sample_none = EvaluationSample(query="Miss", expected_keywords=["Nonexistent"])
        self.assertAlmostEqual(compute_reciprocal_rank(self.chunks, sample_none), 0.0)


if __name__ == "__main__":
    unittest.main()

