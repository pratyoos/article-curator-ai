"""Unit tests for configuration management."""

import os
import unittest
from pathlib import Path
from article_curator.config.settings import Settings, load_env_file


class TestConfiguration(unittest.TestCase):
    """Test suite for settings and environment variable loading."""

    def test_default_settings(self) -> None:
        cfg = Settings()
        self.assertEqual(cfg.chunking.chunk_size, 500)
        self.assertEqual(cfg.chunking.chunk_overlap, 100)
        self.assertEqual(cfg.retrieval.default_top_k, 3)
        self.assertEqual(cfg.embedding.model_name, "hkunlp/instructor-base")
        self.assertEqual(cfg.generation.model_id, "Qwen/Qwen2.5-1.5B-Instruct")

    def test_search_roots(self) -> None:
        cfg = Settings()
        roots = cfg.data_search_roots
        self.assertTrue(len(roots) >= 3)
        self.assertTrue(any("RAG_pipeline" in str(r) for r in roots))

    def test_env_override(self) -> None:
        os.environ["CHUNK_SIZE"] = "750"
        os.environ["DEFAULT_TOP_K"] = "5"
        try:
            cfg = Settings()
            self.assertEqual(cfg.chunking.chunk_size, 750)
            self.assertEqual(cfg.retrieval.default_top_k, 5)
        finally:
            del os.environ["CHUNK_SIZE"]
            del os.environ["DEFAULT_TOP_K"]


if __name__ == "__main__":
    unittest.main()

