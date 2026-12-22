"""Generation module for assembling prompts and synthesizing answers."""

from article_curator.generation.generator import (
    BaseGenerator,
    GenerationError,
    HuggingFaceGenerator,
    MockGenerator,
    get_generator,
)
from article_curator.generation.prompt_templates import (
    build_chat_messages,
    build_completion_prompt,
    build_system_message,
    format_context_block,
)

__all__ = [
    "BaseGenerator",
    "GenerationError",
    "HuggingFaceGenerator",
    "MockGenerator",
    "get_generator",
    "build_chat_messages",
    "build_completion_prompt",
    "build_system_message",
    "format_context_block",
]

