"""Evaluation module for RAG benchmarking."""

from article_curator.evaluation.evaluator import (
    EvaluationMetrics,
    EvaluationSample,
    RAGEvaluator,
    compute_hit_rate,
    compute_reciprocal_rank,
)

__all__ = [
    "EvaluationMetrics",
    "EvaluationSample",
    "RAGEvaluator",
    "compute_hit_rate",
    "compute_reciprocal_rank",
]

