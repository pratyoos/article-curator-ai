"""Document chunking with boundary handling and metadata preservation."""

from typing import Any, Dict, List, Optional
from article_curator.config.settings import settings
from article_curator.ingestion.document_loader import ArticleDocument
from article_curator.utils.logger import get_logger

logger = get_logger("chunking.chunker")


def _recursive_split_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: Optional[List[str]] = None,
) -> List[str]:
    """Pure-Python fallback recursive text splitter when langchain is not available."""
    if not text:
        return []

    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []

    # Find the first separator present in text
    chosen_sep = ""
    for sep in separators:
        if sep == "" or sep in text:
            chosen_sep = sep
            break

    splits = text.split(chosen_sep) if chosen_sep != "" else list(text)

    chunks: List[str] = []
    current_chunk = ""

    for piece in splits:
        separator_to_add = chosen_sep if current_chunk else ""
        candidate = f"{current_chunk}{separator_to_add}{piece}"

        if len(candidate) <= chunk_size:
            current_chunk = candidate
        else:
            if current_chunk.strip():
                chunks.append(current_chunk.strip())

            # Handle overlap if possible
            if chunk_overlap > 0 and len(current_chunk) > chunk_overlap:
                overlap_text = current_chunk[-chunk_overlap:]
                current_chunk = f"{overlap_text}{chosen_sep}{piece}"
            else:
                current_chunk = piece

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


class DocumentChunker:
    """Configurable document chunker with metadata propagation."""

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> None:
        self.chunk_size = chunk_size or settings.chunking.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunking.chunk_overlap

        # Attempt to use LangChain splitter if installed, otherwise use fallback
        self._langchain_splitter = None
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter

            self._langchain_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            logger.debug("Using LangChain RecursiveCharacterTextSplitter")
        except ImportError:
            logger.debug("LangChain text splitter not found; using built-in recursive chunker")

    def split_text(self, text: str) -> List[str]:
        """Split a string into chunk strings.

        Args:
            text: Input string.

        Returns:
            List of chunk strings.
        """
        if not text:
            return []

        if self._langchain_splitter is not None:
            return self._langchain_splitter.split_text(text)

        return _recursive_split_text(
            text=text,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

    def split_document(self, document: ArticleDocument) -> List[ArticleDocument]:
        """Split a single document into chunked documents, preserving metadata.

        Args:
            document: Source document instance.

        Returns:
            List of chunked ArticleDocument instances with chunk index metadata.
        """
        text_chunks = self.split_text(document.page_content)
        chunk_docs: List[ArticleDocument] = []

        total_chunks = len(text_chunks)
        for idx, text in enumerate(text_chunks):
            chunk_meta = dict(document.metadata)
            chunk_meta["chunk_index"] = idx
            chunk_meta["total_chunks"] = total_chunks
            chunk_meta["parent_title"] = document.title
            chunk_meta["parent_url"] = document.url
            chunk_docs.append(ArticleDocument(page_content=text, metadata=chunk_meta))

        return chunk_docs

    def split_documents(self, documents: List[ArticleDocument]) -> List[ArticleDocument]:
        """Split a collection of documents into chunks.

        Args:
            documents: List of input ArticleDocuments.

        Returns:
            Flat list of chunked ArticleDocuments.
        """
        all_chunks: List[ArticleDocument] = []
        for doc in documents:
            all_chunks.extend(self.split_document(doc))

        logger.info(
            "Split %d source documents into %d chunks (size=%d, overlap=%d)",
            len(documents),
            len(all_chunks),
            self.chunk_size,
            self.chunk_overlap,
        )
        return all_chunks

