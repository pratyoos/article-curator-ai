"""Document loading and normalization utilities."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
from article_curator.ingestion.preprocessor import clean_article_text
from article_curator.utils.logger import get_logger

logger = get_logger("ingestion.document_loader")


@dataclass
class ArticleDocument:
    """Standardized document representation for the RAG pipeline."""

    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def title(self) -> str:
        """Convenience accessor for article title."""
        return self.metadata.get("title", "")

    @property
    def url(self) -> str:
        """Convenience accessor for article URL."""
        return self.metadata.get("url", "")

    @property
    def source(self) -> str:
        """Convenience accessor for article source or category."""
        return self.metadata.get("source", "unknown")


def determine_category_from_filename(filename: str) -> str:
    """Infer article category or source from filename.

    Args:
        filename: Name of the JSON file.

    Returns:
        Categorical label (e.g. 'history', 'science', 'theguardian_2025').
    """
    lower = filename.lower()
    for cat in ("history", "science", "linguistics", "mathematics", "philosophy"):
        if f"wikipedia_{cat}" in lower:
            return f"wikipedia_{cat}"
    if "theguardian_2025" in lower:
        return "theguardian_2025"
    if "theguardian" in lower:
        return "theguardian"
    return "general"


def load_articles_from_json(
    file_path: Path,
    min_length: int = 100,
    preprocess_if_needed: bool = False,
) -> List[ArticleDocument]:
    """Load articles from a single JSON file.

    Args:
        file_path: Path to the JSON article file.
        min_length: Minimum required character length for an article.
        preprocess_if_needed: Whether to apply text cleaning if content is raw.

    Returns:
        List of ArticleDocument instances.
    """
    if not file_path.exists():
        logger.warning("Article file does not exist: %s", file_path)
        return []

    category = determine_category_from_filename(file_path.name)
    documents: List[ArticleDocument] = []

    try:
        with file_path.open("r", encoding="utf-8") as f:
            raw_data = json.load(f)
    except json.JSONDecodeError as err:
        logger.error("Failed to decode JSON from %s: %s", file_path, err)
        return []
    except Exception as exc:
        logger.error("Error reading %s: %s", file_path, exc)
        return []

    if isinstance(raw_data, dict):
        articles = [raw_data]
    elif isinstance(raw_data, list):
        articles = raw_data
    else:
        logger.warning("Unrecognized JSON root structure in %s (expected list or dict)", file_path)
        return []

    for idx, item in enumerate(articles):
        if not isinstance(item, dict):
            continue

        raw_text = item.get("text") or item.get("content") or ""
        if preprocess_if_needed:
            text = clean_article_text(raw_text)
        else:
            text = raw_text.strip()

        if len(text) < min_length:
            continue

        metadata = {
            "title": item.get("title", f"Document-{idx}"),
            "url": item.get("url", ""),
            "source": category,
            "filename": file_path.name,
        }
        if "category" in item:
            metadata["original_category"] = item["category"]

        documents.append(ArticleDocument(page_content=text, metadata=metadata))

    logger.info("Loaded %d documents from %s", len(documents), file_path.name)
    return documents


def load_all_cleaned_documents(
    directory: Path,
    min_length: int = 100,
) -> Dict[str, List[ArticleDocument]]:
    """Scan a directory for cleaned JSON files and load them grouped by category.

    Args:
        directory: Directory containing cleaned JSON article files.
        min_length: Minimum text length to include.

    Returns:
        Dictionary mapping category names to lists of ArticleDocument instances.
    """
    grouped_documents: Dict[str, List[ArticleDocument]] = {
        "wiki_history": [],
        "wiki_science": [],
        "wiki_linguistics": [],
        "wiki_mathematics": [],
        "wiki_philosophy": [],
        "theguardian_2025": [],
        "theguardian_before": [],
    }

    if not directory.exists() or not directory.is_dir():
        logger.warning("Directory does not exist for loading documents: %s", directory)
        return grouped_documents

    for json_file in sorted(directory.glob("*.json")):
        name = json_file.name
        docs = load_articles_from_json(json_file, min_length=min_length)

        if "wikipedia_history" in name:
            grouped_documents["wiki_history"].extend(docs)
        elif "wikipedia_science" in name:
            grouped_documents["wiki_science"].extend(docs)
        elif "wikipedia_linguistics" in name:
            grouped_documents["wiki_linguistics"].extend(docs)
        elif "wikipedia_mathematics" in name:
            grouped_documents["wiki_mathematics"].extend(docs)
        elif "wikipedia_philosophy" in name:
            grouped_documents["wiki_philosophy"].extend(docs)
        elif "theguardian_2025" in name:
            grouped_documents["theguardian_2025"].extend(docs)
        elif "theguardian" in name:
            grouped_documents["theguardian_before"].extend(docs)

    total_loaded = sum(len(v) for v in grouped_documents.values())
    logger.info("Total articles loaded across all categories: %d", total_loaded)
    return grouped_documents

