"""Unit tests for document chunking."""

import unittest
from article_curator.chunking.chunker import DocumentChunker
from article_curator.ingestion.document_loader import ArticleDocument


class TestChunking(unittest.TestCase):
    """Test suite for document chunking boundaries and metadata."""

    def setUp(self) -> None:
        self.chunker = DocumentChunker(chunk_size=100, chunk_overlap=20)

    def test_empty_string(self) -> None:
        chunks = self.chunker.split_text("")
        self.assertEqual(chunks, [])

    def test_short_text_single_chunk(self) -> None:
        text = "This is a brief single sentence within size limit."
        chunks = self.chunker.split_text(text)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], text)

    def test_long_text_split_with_boundaries(self) -> None:
        words = ["word" + str(i) for i in range(50)]
        long_text = " ".join(words)
        chunks = self.chunker.split_text(long_text)
        self.assertTrue(len(chunks) > 1)

        # All chunks must satisfy chunk size limit
        for chunk in chunks:
            self.assertTrue(len(chunk) <= 120)  # Allowance for word boundary completion

    def test_document_metadata_preservation(self) -> None:
        long_text = "Paragraph one with sufficient content. " * 10
        doc = ArticleDocument(
            page_content=long_text,
            metadata={"title": "Test Title", "url": "https://example.com/test", "source": "test_src"},
        )
        chunk_docs = self.chunker.split_document(doc)

        self.assertTrue(len(chunk_docs) > 1)
        for idx, chunk in enumerate(chunk_docs):
            self.assertEqual(chunk.metadata["parent_title"], "Test Title")
            self.assertEqual(chunk.metadata["parent_url"], "https://example.com/test")
            self.assertEqual(chunk.metadata["chunk_index"], idx)
            self.assertEqual(chunk.metadata["total_chunks"], len(chunk_docs))
            self.assertEqual(chunk.title, "Test Title")
            self.assertEqual(chunk.url, "https://example.com/test")


if __name__ == "__main__":
    unittest.main()

