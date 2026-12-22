"""Unit tests for document loading and text preprocessing."""

import json
import tempfile
import unittest
from pathlib import Path
from article_curator.ingestion.document_loader import (
    determine_category_from_filename,
    load_all_cleaned_documents,
    load_articles_from_json,
)
from article_curator.ingestion.preprocessor import clean_article_batch, clean_article_text


class TestIngestion(unittest.TestCase):
    """Test suite for article ingestion and preprocessing."""

    def test_clean_article_text_removes_citations(self) -> None:
        raw = "Albert Einstein [1] was a physicist [ 12 ]. He won the Nobel Prize [citation needed]."
        cleaned = clean_article_text(raw)
        self.assertNotIn("[1]", cleaned)
        self.assertNotIn("[ 12 ]", cleaned)
        self.assertIn("Albert Einstein was a physicist", cleaned)

    def test_clean_article_text_normalizes_whitespace(self) -> None:
        raw = "Line one\n\nLine two\t\twith   excessive    spaces."
        cleaned = clean_article_text(raw)
        self.assertEqual(cleaned, "Line one Line two with excessive spaces.")

    def test_clean_article_batch(self) -> None:
        batch = ["Text [1]", "Text [2]"]
        cleaned_batch = clean_article_batch(batch)
        self.assertEqual(cleaned_batch, ["Text", "Text"])

    def test_determine_category_from_filename(self) -> None:
        self.assertEqual(
            determine_category_from_filename("wikipedia_history_cleaned.json"),
            "wikipedia_history",
        )
        self.assertEqual(
            determine_category_from_filename("theguardian_2025.json"),
            "theguardian_2025",
        )
        self.assertEqual(
            determine_category_from_filename("random_file.json"),
            "general",
        )

    def test_load_articles_from_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = Path(tmpdir) / "wikipedia_science_sample.json"
            sample_data = [
                {
                    "title": "Quantum Mechanics",
                    "url": "https://en.wikipedia.org/wiki/Quantum_mechanics",
                    "text": "Quantum mechanics is a fundamental theory in physics describing nature at atomic scales.",
                },
                {
                    "title": "Too Short",
                    "url": "https://example.com/short",
                    "text": "Tiny text",
                },
            ]
            file_path.write_text(json.dumps(sample_data), encoding="utf-8")

            docs = load_articles_from_json(file_path, min_length=20)
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0].title, "Quantum Mechanics")
            self.assertEqual(docs[0].url, "https://en.wikipedia.org/wiki/Quantum_mechanics")
            self.assertEqual(docs[0].source, "wikipedia_science")

    def test_load_articles_malformed_json_resilience(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_file = Path(tmpdir) / "bad.json"
            bad_file.write_text("{ broken json content", encoding="utf-8")

            # Should not raise exception, but return empty list and log error
            docs = load_articles_from_json(bad_file)
            self.assertEqual(docs, [])


if __name__ == "__main__":
    unittest.main()

