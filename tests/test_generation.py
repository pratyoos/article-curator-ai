"""Unit tests for prompt formatting and generation."""

import unittest
from article_curator.generation.generator import MockGenerator
from article_curator.generation.prompt_templates import (
    build_chat_messages,
    build_completion_prompt,
    build_system_message,
    format_context_block,
)
from article_curator.retrieval.retriever import RetrievedChunk


class TestGeneration(unittest.TestCase):
    """Test suite for RAG prompt construction and generation."""

    def setUp(self) -> None:
        self.chunks = [
            RetrievedChunk(
                content="Photosynthesis converts light into chemical energy.",
                metadata={"title": "Biology", "url": "https://wiki.org/bio"},
                distance=0.1,
                score=0.9,
            ),
            RetrievedChunk(
                content="Chlorophyll is the green pigment responsible for absorbing light.",
                metadata={"title": "Plant Science", "url": "https://wiki.org/plants"},
                distance=0.2,
                score=0.8,
            ),
        ]

    def test_format_context_block(self) -> None:
        context_str = format_context_block(self.chunks)
        self.assertIn("Source 1 (Biology):", context_str)
        self.assertIn("Photosynthesis converts light", context_str)
        self.assertIn("Source 2 (Plant Science):", context_str)

    def test_format_context_block_truncation(self) -> None:
        context_str = format_context_block(self.chunks, max_chars_per_chunk=20)
        self.assertIn("[truncated]", context_str)

    def test_build_chat_messages(self) -> None:
        messages = build_chat_messages("What is photosynthesis?", self.chunks)
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("What is photosynthesis?", messages[1]["content"])
        self.assertIn("Photosynthesis converts light", messages[1]["content"])

    def test_build_completion_prompt(self) -> None:
        prompt = build_completion_prompt("Explain chlorophyll.", self.chunks)
        self.assertIn("Context:", prompt)
        self.assertIn("Question:\nExplain chlorophyll.", prompt)
        self.assertTrue(prompt.endswith("Answer:\n"))

    def test_mock_generator(self) -> None:
        gen = MockGenerator(prefix="Test Generator: ")
        answer = gen.generate_answer("How does light absorption work?", self.chunks)
        self.assertIn("Test Generator:", answer)
        self.assertIn("Biology", answer)


if __name__ == "__main__":
    unittest.main()

