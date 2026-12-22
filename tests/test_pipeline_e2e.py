"""End-to-end integration and smoke verification tests."""

import json
import tempfile
import unittest
from pathlib import Path
from article_curator.api import create_app
from article_curator.embeddings.embedder import MockEmbedder
from article_curator.generation.generator import MockGenerator
from article_curator.pipeline import QueryResult, RAGPipeline
from article_curator.retrieval.retriever import Retriever
from article_curator.retrieval.vector_store import FaissVectorStore


class TestPipelineE2E(unittest.TestCase):
    """End-to-end test suite for the complete RAG pipeline."""

    def test_e2e_build_and_query(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            doc_file = tmppath / "wikipedia_science_sample.json"
            articles = [
                {
                    "title": "Iron Ore",
                    "url": "https://en.wikipedia.org/wiki/Iron_ore",
                    "text": (
                        "Iron ores are rocks and minerals from which metallic iron can be extracted. "
                        "The primary iron minerals are hematite and magnetite. "
                        "Magnetite possesses magnetic properties and has a higher iron content than hematite."
                    ),
                },
                {
                    "title": "Copper",
                    "url": "https://en.wikipedia.org/wiki/Copper",
                    "text": (
                        "Copper is a chemical element with symbol Cu and atomic number 29. "
                        "It is a soft, malleable, and ductile metal with very high thermal and electrical conductivity."
                    ),
                },
            ]
            doc_file.write_text(json.dumps(articles), encoding="utf-8")

            index_path = tmppath / "vector_db.index"
            chunks_path = tmppath / "chunks.pkl"

            pipeline = RAGPipeline.build_from_documents(
                documents_dir=tmppath,
                output_index_path=index_path,
                output_chunks_path=chunks_path,
                use_mock=True,
            )

            # Query the pipeline
            result: QueryResult = pipeline.query("What are the primary iron minerals?", top_k=2)

            # Assertions on query result
            self.assertEqual(result.question, "What are the primary iron minerals?")
            self.assertTrue(len(result.answer) > 0)
            self.assertTrue(len(result.sources) > 0)
            self.assertTrue(len(result.retrieved_chunks) > 0)

            # Assertions on timing metrics
            timing = result.timing
            self.assertIn("retrieval_seconds", timing)
            self.assertIn("generation_seconds", timing)
            self.assertIn("total_seconds", timing)
            self.assertTrue(timing["total_seconds"] >= 0.0)

            # Verify serialization to dictionary matches schema
            d = result.to_dict()
            self.assertIn("answer", d)
            self.assertIn("sources", d)
            self.assertIn("timing", d)

    def test_api_app_endpoints(self) -> None:
        # Build minimal mock pipeline
        dim = 32
        store = FaissVectorStore.create_l2(dim)
        embedder = MockEmbedder(dimension=dim)
        from article_curator.ingestion.document_loader import ArticleDocument

        chunks = [
            ArticleDocument(
                page_content="Sample document content for API testing.",
                metadata={"title": "Test Title", "url": "https://test.com"},
            )
        ]
        store.add(embedder.encode_documents([c.page_content for c in chunks]))
        retriever = Retriever(embedder=embedder, vector_store=store, chunks=chunks)
        generator = MockGenerator()
        pipeline = RAGPipeline(retriever=retriever, generator=generator)

        # Create FastAPI app with injected pipeline
        app = create_app(pipeline=pipeline)

        # Verify endpoint routes exist
        routes = [route.path for route in app.routes]
        self.assertIn("/", routes)
        self.assertIn("/health", routes)
        self.assertIn("/query", routes)


if __name__ == "__main__":
    unittest.main()

