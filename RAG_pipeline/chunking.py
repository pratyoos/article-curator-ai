"""Backward-compatibility facade for document chunking."""

from pathlib import Path
from typing import List
from article_curator.chunking.chunker import DocumentChunker
from article_curator.config.settings import settings
from article_curator.ingestion.document_loader import ArticleDocument
from article_curator.utils.logger import get_logger
from article_curator.utils.serialization import safe_dump_pickle

logger = get_logger("legacy.chunking")

_DIR = Path(__file__).parent


def chunk_all_documents() -> List[ArticleDocument]:
    """Execute document chunking across all corpus categories."""
    from RAG_pipeline.documents import (
        the_guardian_2025,
        the_guardian_before,
        wiki_history,
        wiki_linguistics,
        wiki_mathematics,
        wiki_philosophy,
        wiki_science,
    )

    chunker = DocumentChunker(
        chunk_size=settings.chunking.chunk_size,
        chunk_overlap=settings.chunking.chunk_overlap,
    )

    chunks: List[ArticleDocument] = []
    for doc_group in (
        wiki_science,
        wiki_philosophy,
        wiki_history,
        wiki_mathematics,
        wiki_linguistics,
        the_guardian_2025,
        the_guardian_before,
    ):
        chunks.extend(chunker.split_documents(list(doc_group)))

    return chunks


class _LazyChunksList:
    def __init__(self) -> None:
        self._chunks: List[ArticleDocument] = []
        self._loaded = False

    def _ensure_loaded(self) -> List[ArticleDocument]:
        if not self._loaded:
            self._chunks = chunk_all_documents()
            self._loaded = True
        return self._chunks

    def __iter__(self):
        return iter(self._ensure_loaded())

    def __len__(self) -> int:
        return len(self._ensure_loaded())

    def __getitem__(self, idx):
        return self._ensure_loaded()[idx]


all_chunks = _LazyChunksList()

if __name__ == "__main__":
    out_file = _DIR / "chunks.pkl"
    chunks_list = list(all_chunks)
    logger.info("Total chunks ready for embeddings: %d", len(chunks_list))
    safe_dump_pickle(chunks_list, out_file)
    print(f"Chunks saved to {out_file}")
