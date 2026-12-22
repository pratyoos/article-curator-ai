"""Testing script for verifying RAG pipeline retrieval and generation."""

import sys
from article_curator.pipeline import get_pipeline
from article_curator.utils.logger import configure_logging, get_logger

logger = get_logger("query_testing")


def run_test_query(query: str = "What are the ores of iron and their properties", k: int = 5) -> None:
    """Execute a test query against the RAG pipeline and display results."""
    configure_logging(level="INFO")
    logger.info("Initializing RAG pipeline for test query...")

    pipeline = get_pipeline()
    logger.info("Submitting query: %r (top_k=%d)", query, k)

    result = pipeline.query(query, top_k=k)

    print("\n" + "=" * 60)
    print("TEST QUERY EXECUTION")
    print("=" * 60)
    print(f"Question : {result.question}")
    print("-" * 60)
    print(f"Answer   :\n{result.answer}\n")
    print("-" * 60)
    print("Retrieved Sources:")
    for idx, chunk in enumerate(result.retrieved_chunks, start=1):
        print(f"  [{idx}] Title: {chunk.title} | Score: {chunk.score:.4f}")
        print(f"      URL  : {chunk.url}")
        print(f"      Text : {chunk.preview(140)}\n")

    print("Timing Profile:")
    for metric, duration in result.timing.items():
        print(f"  - {metric}: {duration:.3f}s")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    test_q = sys.argv[1] if len(sys.argv) > 1 else "What are the ores of iron and their properties"
    run_test_query(test_q)
