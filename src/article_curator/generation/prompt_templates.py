"""Prompt construction and context assembly for RAG generation."""

from typing import Any, Dict, List, Optional
from article_curator.config.settings import settings
from article_curator.retrieval.retriever import RetrievedChunk


def format_context_block(
    chunks: List[RetrievedChunk],
    max_chars_per_chunk: Optional[int] = None,
) -> str:
    """Format a list of retrieved chunks into an indexed context string.

    Args:
        chunks: List of retrieved chunks.
        max_chars_per_chunk: Optional character limit per chunk.

    Returns:
        Formatted context block with numbered sources.
    """
    limit = (
        max_chars_per_chunk
        if max_chars_per_chunk is not None
        else settings.generation.max_chars_per_chunk
    )

    context_segments: List[str] = []
    for i, chunk in enumerate(chunks):
        content = chunk.content.strip()
        if limit > 0 and len(content) > limit:
            content = content[:limit].rstrip() + "\n...[truncated]"

        source_info = f"Source {i + 1}"
        if chunk.title:
            source_info += f" ({chunk.title})"
        context_segments.append(f"{source_info}:\n{content}")

    return "\n\n".join(context_segments)


def build_system_message() -> str:
    """Return standard system instructions for synthesis."""
    return (
        "You are a helpful assistant that answers questions using ONLY the provided sources. "
        "Synthesize information from ALL sources given. "
        "Give a complete and coherent answer. "
        "Do not cut off mid sentence. "
        "If the sources do not contain enough information say so clearly."
    )


def build_chat_messages(
    question: str,
    chunks: List[RetrievedChunk],
    system_instruction: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Build a list of message dicts ready for tokenizer chat templates.

    Args:
        question: User query.
        chunks: Retrieved context chunks.
        system_instruction: Optional system prompt override.

    Returns:
        List of message dicts with 'role' and 'content'.
    """
    context_str = format_context_block(chunks)
    system_text = system_instruction or build_system_message()

    user_text = (
        f"Question: {question}\n\n"
        f"{context_str}\n\n"
        "Based on ALL the sources above provide a complete answer to the question."
    )

    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]


def build_completion_prompt(question: str, chunks: List[RetrievedChunk]) -> str:
    """Build a plain-text prompt suitable for standard completion pipelines."""
    context_str = format_context_block(chunks)
    return (
        "Use the following context to answer the question.\n\n"
        f"Context:\n{context_str}\n\n"
        f"Question:\n{question}\n\n"
        "Answer:\n"
    )

