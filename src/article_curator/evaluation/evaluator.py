"""Evaluation metrics and benchmark runner for RAG performance verification."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from article_curator.retrieval.retriever import RetrievedChunk
from article_curator.utils.logger import get_logger

logger = get_logger("evaluation.evaluator")


@dataclass
class EvaluationSample:
    """A single evaluation query sample with ground-truth expectations."""

    query: str
    expected_keywords: List[str] = field(default_factory=list)
    expected_urls: List[str] = field(default_factory=list)
    expected_categories: List[str] = field(default_factory=list)


@dataclass
class EvaluationMetrics:
    """Summary metrics of RAG pipeline evaluation."""

    total_queries: int
    hit_rate: float
    mrr: float  # Mean Reciprocal Rank
    average_retrieval_time_ms: float
    details: List[Dict[str, Any]] = field(default_factory=list)


def compute_hit_rate(retrieved: List[RetrievedChunk], sample: EvaluationSample) -> bool:
    """Check if any retrieved chunk satisfies the sample expectation.

    Args:
        retrieved: List of retrieved chunks.
        sample: Evaluation sample ground truth.

    Returns:
        True if at least one expected keyword, URL, or category matches.
    """
    if not sample.expected_keywords and not sample.expected_urls and not sample.expected_categories:
        return len(retrieved) > 0

    for chunk in retrieved:
        content_lower = chunk.content.lower()
        chunk_url = chunk.url.lower()
        chunk_source = chunk.source.lower()

        # Check URL match
        if any(expected_url.lower() in chunk_url for expected_url in sample.expected_urls):
            return True

        # Check keyword matches
        if any(kw.lower() in content_lower for kw in sample.expected_keywords):
            return True

        # Check category match
        if any(cat.lower() in chunk_source for cat in sample.expected_categories):
            return True

    return False


def compute_reciprocal_rank(retrieved: List[RetrievedChunk], sample: EvaluationSample) -> float:
    """Compute Reciprocal Rank (1/rank) for the first relevant chunk retrieved.

    Args:
        retrieved: Ordered list of retrieved chunks.
        sample: Ground truth expectation.

    Returns:
        Reciprocal rank float between 0.0 and 1.0.
    """
    for rank, chunk in enumerate(retrieved, start=1):
        content_lower = chunk.content.lower()
        chunk_url = chunk.url.lower()
        chunk_source = chunk.source.lower()

        if any(u.lower() in chunk_url for u in sample.expected_urls):
            return 1.0 / rank
        if any(kw.lower() in content_lower for kw in sample.expected_keywords):
            return 1.0 / rank
        if any(c.lower() in chunk_source for c in sample.expected_categories):
            return 1.0 / rank

    return 0.0


class RAGEvaluator:
    """Benchmark runner for assessing retrieval quality against test sets."""

    def __init__(self, pipeline: Any) -> None:
        self.pipeline = pipeline

    def evaluate_samples(self, samples: List[EvaluationSample], top_k: int = 5) -> EvaluationMetrics:
        """Run evaluation across a benchmark test set.

        Args:
            samples: List of EvaluationSample instances.
            top_k: Top-k chunks to retrieve per sample.

        Returns:
            EvaluationMetrics summary.
        """
        if not samples:
            return EvaluationMetrics(
                total_queries=0,
                hit_rate=0.0,
                mrr=0.0,
                average_retrieval_time_ms=0.0,
            )

        hits = 0
        total_rr = 0.0
        total_time_ms = 0.0
        details = []

        for sample in samples:
            result = self.pipeline.query(sample.query, top_k=top_k)
            retrieved = result.retrieved_chunks

            is_hit = compute_hit_rate(retrieved, sample)
            rr = compute_reciprocal_rank(retrieved, sample)

            if is_hit:
                hits += 1
            total_rr += rr
            total_time_ms += result.timing.get("retrieval_seconds", 0.0) * 1000

            details.append({
                "query": sample.query,
                "hit": is_hit,
                "reciprocal_rank": rr,
                "retrieved_count": len(retrieved),
            })

        n = len(samples)
        metrics = EvaluationMetrics(
            total_queries=n,
            hit_rate=hits / n,
            mrr=total_rr / n,
            average_retrieval_time_ms=total_time_ms / n,
            details=details,
        )
        logger.info(
            "Evaluation complete: Hit Rate=%.2f%%, MRR=%.3f, Avg Time=%.1fms",
            metrics.hit_rate * 100,
            metrics.mrr,
            metrics.average_retrieval_time_ms,
        )
        return metrics

