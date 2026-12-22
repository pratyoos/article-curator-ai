"""Backward-compatibility facade for document loading."""

from pathlib import Path
from typing import Dict, List
from article_curator.ingestion.document_loader import (
    ArticleDocument,
    load_all_cleaned_documents,
)
from article_curator.utils.logger import get_logger

logger = get_logger("legacy.documents")

_DIR = Path(__file__).parent


def load_documents_corpus(data_dir: Path = _DIR) -> Dict[str, List[ArticleDocument]]:
    """Load documents grouped by category."""
    return load_all_cleaned_documents(data_dir)


# Lazy / cached document groupings
_corpus = None


def _get_corpus() -> Dict[str, List[ArticleDocument]]:
    global _corpus
    if _corpus is None:
        _corpus = load_documents_corpus(_DIR)
    return _corpus


class _LazyCategoryList:
    """Wrapper providing backward compatibility for module-level document lists."""

    def __init__(self, key: str) -> None:
        self.key = key

    def _items(self) -> List[ArticleDocument]:
        return _get_corpus().get(self.key, [])

    def __iter__(self):
        return iter(self._items())

    def __len__(self) -> int:
        return len(self._items())

    def __getitem__(self, idx):
        return self._items()[idx]


wiki_history = _LazyCategoryList("wiki_history")
wiki_science = _LazyCategoryList("wiki_science")
wiki_linguistics = _LazyCategoryList("wiki_linguistics")
wiki_mathematics = _LazyCategoryList("wiki_mathematics")
wiki_philosophy = _LazyCategoryList("wiki_philosophy")
the_guardian_2025 = _LazyCategoryList("theguardian_2025")
the_guardian_before = _LazyCategoryList("theguardian_before")

if __name__ == "__main__":
    corpus = _get_corpus()
    print("Documents loaded:", {k: len(v) for k, v in corpus.items()})
