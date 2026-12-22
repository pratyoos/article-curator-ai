"""Article Curator AI: A modular, production-grade RAG pipeline."""

from article_curator.config.settings import Settings, settings

__version__ = "1.0.0"

# Guarded top-level exports for environments where ML packages are being configured
try:
    from article_curator.chunking.chunker import DocumentChunker
    from article_curator.ingestion.document_loader import (
        ArticleDocument,
        load_all_cleaned_documents,
        load_articles_from_json,
    )
    from article_curator.embeddings.embedder import (
        BaseEmbedder,
        InstructorEmbedder,
        MockEmbedder,
        get_embedder,
    )
    from article_curator.generation.generator import (
        BaseGenerator,
        HuggingFaceGenerator,
        MockGenerator,
        get_generator,
    )
    from article_curator.pipeline import QueryResult, RAGPipeline, get_pipeline
    from article_curator.retrieval.retriever import RetrievedChunk, Retriever
    from article_curator.retrieval.vector_store import FaissVectorStore

    __all__ = [
        "__version__",
        "settings",
        "Settings",
        "ArticleDocument",
        "load_articles_from_json",
        "load_all_cleaned_documents",
        "DocumentChunker",
        "BaseEmbedder",
        "InstructorEmbedder",
        "MockEmbedder",
        "get_embedder",
        "FaissVectorStore",
        "RetrievedChunk",
        "Retriever",
        "BaseGenerator",
        "HuggingFaceGenerator",
        "MockGenerator",
        "get_generator",
        "QueryResult",
        "RAGPipeline",
        "get_pipeline",
    ]
except ImportError:
    __all__ = ["__version__", "settings", "Settings"]
