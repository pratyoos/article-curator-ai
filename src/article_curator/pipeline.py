"""High-level end-to-end RAG pipeline orchestration."""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
from article_curator.chunking.chunker import DocumentChunker
from article_curator.config.settings import settings
from article_curator.embeddings.embedder import BaseEmbedder, get_embedder
from article_curator.generation.generator import BaseGenerator, get_generator
from article_curator.ingestion.document_loader import (
    ArticleDocument,
    load_all_cleaned_documents,
)
from article_curator.retrieval.retriever import RetrievedChunk, Retriever
from article_curator.retrieval.vector_store import (
    FaissVectorStore,
    resolve_vector_asset,
)
from article_curator.utils.logger import get_logger
from article_curator.utils.serialization import safe_dump_pickle, safe_load_pickle

logger = get_logger("pipeline")


@dataclass
class QueryResult:
    """Consolidated result returned by a RAG pipeline query."""

    question: str
    answer: str
    sources: List[str]
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)
    timing: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary matching API response schema."""
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": self.sources,
            "timing": self.timing,
        }


class RAGPipeline:
    """End-to-end Retrieval-Augmented Generation pipeline."""

    def __init__(
        self,
        retriever: Retriever,
        generator: BaseGenerator,
    ) -> None:
        self.retriever = retriever
        self.generator = generator

    @classmethod
    def from_pretrained(
        cls,
        vector_db_file: Optional[str] = None,
        chunks_file: Optional[str] = None,
        use_mock: bool = False,
    ) -> "RAGPipeline":
        """Factory constructor that resolves resources, initializes models, and builds the pipeline.

        Args:
            vector_db_file: Optional filename of the FAISS index.
            chunks_file: Optional filename of the pickled chunks.
            use_mock: If True, uses offline mock models.

        Returns:
            Configured and preloaded RAGPipeline instance.
        """
        t0 = time.perf_counter()
        logger.info("Initializing RAGPipeline from pretrained artifacts")

        idx_name = vector_db_file or settings.vector_db.vector_db_file
        chk_name = chunks_file or settings.vector_db.chunks_file

        index_path = resolve_vector_asset(idx_name)
        chunks_path = resolve_vector_asset(chk_name)

        logger.info("Loading FAISS index from %s", index_path)
        vector_store = FaissVectorStore.load(index_path)

        logger.info("Loading chunks from %s", chunks_path)
        chunks = safe_load_pickle(chunks_path)
        logger.info("Loaded %d document chunks", len(chunks))

        embedder = get_embedder(use_mock=use_mock)
        generator = get_generator(use_mock=use_mock)

        retriever = Retriever(
            embedder=embedder,
            vector_store=vector_store,
            chunks=chunks,
        )

        elapsed = time.perf_counter() - t0
        logger.info("RAGPipeline initialized successfully in %.2f seconds", elapsed)
        return cls(retriever=retriever, generator=generator)

    def query(self, question: str, top_k: Optional[int] = None) -> QueryResult:
        """Execute a full RAG retrieval and synthesis cycle.

        Args:
            question: User inquiry string.
            top_k: Optional count of chunks to retrieve.

        Returns:
            QueryResult containing the synthesized answer, sources, and timing metrics.
        """
        t_start = time.perf_counter()

        # Step 1: Retrieval
        t_ret_start = time.perf_counter()
        retrieved = self.retriever.retrieve(question, top_k=top_k)
        retrieval_seconds = time.perf_counter() - t_ret_start

        # Step 2: Generation
        t_gen_start = time.perf_counter()
        answer = self.generator.generate_answer(question, retrieved)
        generation_seconds = time.perf_counter() - t_gen_start

        total_seconds = time.perf_counter() - t_start

        # Extract unique sources
        sources: List[str] = []
        for c in retrieved:
            src = c.url or c.title
            if src and src not in sources:
                sources.append(src)

        timing = {
            "retrieval_seconds": retrieval_seconds,
            "generation_seconds": generation_seconds,
            "total_seconds": total_seconds,
        }

        return QueryResult(
            question=question,
            answer=answer,
            sources=sources,
            retrieved_chunks=retrieved,
            timing=timing,
        )

    @classmethod
    def build_from_documents(
        cls,
        documents_dir: Path,
        output_index_path: Path,
        output_chunks_path: Path,
        use_mock: bool = False,
    ) -> "RAGPipeline":
        """Ingest raw documents, split them, embed, save artifacts, and return ready pipeline.

        Args:
            documents_dir: Directory containing cleaned article JSON files.
            output_index_path: Target path for the FAISS index file.
            output_chunks_path: Target path for the chunks pickle file.
            use_mock: Whether to use mock models.

        Returns:
            Ready RAGPipeline instance.
        """
        logger.info("Starting corpus ingestion from %s", documents_dir)
        grouped_docs = load_all_cleaned_documents(documents_dir)
        all_docs: List[ArticleDocument] = []
        for cat_docs in grouped_docs.values():
            all_docs.extend(cat_docs)

        if not all_docs:
            raise ValueError(f"No documents found in {documents_dir}")

        chunker = DocumentChunker()
        chunks = chunker.split_documents(all_docs)

        embedder = get_embedder(use_mock=use_mock)
        texts_to_embed = [c.page_content for c in chunks]
        embeddings = embedder.encode_documents(texts_to_embed)

        vector_store = FaissVectorStore.create_l2(dimension=embeddings.shape[1])
        vector_store.add(embeddings)

        vector_store.save(output_index_path)
        safe_dump_pickle(chunks, output_chunks_path)

        generator = get_generator(use_mock=use_mock)
        retriever = Retriever(embedder=embedder, vector_store=vector_store, chunks=chunks)
        return cls(retriever=retriever, generator=generator)


# Global singleton instance cache
_GLOBAL_PIPELINE: Optional[RAGPipeline] = None


def get_pipeline(use_mock: bool = False) -> RAGPipeline:
    """Access or lazily initialize the singleton RAGPipeline instance.

    Args:
        use_mock: Whether to initialize with mock models if not already created.

    Returns:
        Shared RAGPipeline instance.
    """
    global _GLOBAL_PIPELINE
    if _GLOBAL_PIPELINE is None:
        _GLOBAL_PIPELINE = RAGPipeline.from_pretrained(use_mock=use_mock)
    return _GLOBAL_PIPELINE

