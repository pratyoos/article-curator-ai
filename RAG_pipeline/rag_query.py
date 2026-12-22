"""Backward-compatibility facade for RAG queries."""

from typing import Any, List, Optional, Tuple
from article_curator.pipeline import QueryResult, RAGPipeline, get_pipeline
from article_curator.retrieval.retriever import RetrievedChunk
from article_curator.utils.logger import get_logger

logger = get_logger("legacy.rag_query")


class RAGQuery:
    """Compatibility wrapper mimicking legacy RAGQuery interface."""

    def __init__(
        self,
        index_path: Optional[str] = None,
        chunks_path: Optional[str] = None,
        use_mock: bool = False,
    ) -> None:
        self.pipeline = RAGPipeline.from_pretrained(
            vector_db_file=index_path,
            chunks_file=chunks_path,
            use_mock=use_mock,
        )

    def query(self, question: str, k: int = 10) -> Tuple[str, List[RetrievedChunk]]:
        """Query the RAG pipeline and return the answer string and retrieved chunks."""
        result: QueryResult = self.pipeline.query(question, top_k=k)
        return result.answer, result.retrieved_chunks


# Global singleton instance for reuse
_rag_instance: Optional[RAGQuery] = None


def get_rag_instance(use_mock: bool = False) -> RAGQuery:
    """Access or initialize the global legacy RAGQuery instance."""
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = RAGQuery(use_mock=use_mock)
    return _rag_instance


def query_rag(question: str, k: int = 10) -> Tuple[str, List[RetrievedChunk]]:
    """Convenience helper to query the RAG pipeline."""
    rag = get_rag_instance()
    return rag.query(question, k)
