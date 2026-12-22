"""Text preprocessing and cleaning utilities for raw crawled articles."""

import re
from typing import List
from article_curator.utils.logger import get_logger

logger = get_logger("ingestion.preprocessor")

# Compiled regex patterns for performance
CITATION_PATTERN = re.compile(r"\[\s*\d+\s*\]")
BRACKET_PATTERN = re.compile(r"\[+[^\[\]]*\]+")
WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_article_text(text: str) -> str:
    """Clean raw scraped text by removing citations, extraneous brackets, and normalizing whitespace.

    Args:
        text: Raw text string from crawled article.

    Returns:
        Cleaned, normalized text string.
    """
    if not text:
        return ""

    # Remove standard Wikipedia numerical citations, e.g. [1], [ 23 ]
    cleaned = CITATION_PATTERN.sub("", text)

    # Remove lingering bracketed metadata
    cleaned = BRACKET_PATTERN.sub("", cleaned)

    # Replace newlines and tabs with spaces
    cleaned = cleaned.replace("\n", " ").replace("\t", " ")

    # Collapse consecutive whitespace
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned)

    return cleaned.strip()


def clean_article_batch(texts: List[str]) -> List[str]:
    """Clean a batch of text strings.

    Args:
        texts: List of raw article strings.

    Returns:
        List of cleaned article strings.
    """
    logger.debug("Cleaning batch of %d text articles", len(texts))
    return [clean_article_text(t) for t in texts]

