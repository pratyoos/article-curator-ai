"""Serialization and deserialization utilities with compatibility fallbacks."""

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional
from article_curator.utils.logger import get_logger

logger = get_logger("utils.serialization")


class CompatDocument:
    """Fallback placeholder for pickled langchain Document objects."""

    def __init__(self, page_content: str = "", metadata: Optional[Dict[str, Any]] = None) -> None:
        self.page_content = page_content
        self.metadata = metadata or {}

    def __repr__(self) -> str:
        return f"CompatDocument(page_content={self.page_content[:30]!r}..., metadata={self.metadata})"


class CompatUnpickler(pickle.Unpickler):
    """Pickle unpickler that falls back to CompatDocument if langchain is absent."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "langchain_core.documents.base" and name == "Document":
            return CompatDocument
        return super().find_class(module, name)


def safe_load_pickle(path: Path) -> Any:
    """Load pickled data safely, falling back to compatibility classes if needed.

    Args:
        path: Path to the pickle file.

    Returns:
        The deserialized object.

    Raises:
        FileNotFoundError: If the file does not exist.
        pickle.UnpicklingError: If unpickling fails.
    """
    if not path.exists():
        raise FileNotFoundError(f"Pickle file not found at: {path}")

    with path.open("rb") as f:
        try:
            return pickle.load(f)
        except ModuleNotFoundError as err:
            logger.warning(
                "Module not found during unpickling (%s). Retrying with CompatUnpickler.",
                err.name,
            )

    with path.open("rb") as f:
        return CompatUnpickler(f).load()


def safe_dump_pickle(data: Any, path: Path) -> None:
    """Safely dump data to a pickle file, ensuring parent directories exist.

    Args:
        data: The object to serialize.
        path: Path to the target pickle file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.debug("Serialized data saved to %s", path)


def extract_chunk_payload(chunk: Any) -> Dict[str, Any]:
    """Normalize a document chunk object into a standard dictionary.

    Args:
        chunk: Document object (LangChain Document, CompatDocument, or dict).

    Returns:
        Dictionary with 'page_content' and 'metadata' keys.
    """
    if isinstance(chunk, dict):
        return {
            "page_content": chunk.get("page_content", chunk.get("text", "")),
            "metadata": chunk.get("metadata", {}),
        }

    if hasattr(chunk, "page_content") and hasattr(chunk, "metadata"):
        return {
            "page_content": getattr(chunk, "page_content", ""),
            "metadata": getattr(chunk, "metadata", {}) or {},
        }

    raw = getattr(chunk, "__dict__", {})
    nested = raw.get("__dict__", raw)
    if isinstance(nested, dict):
        return {
            "page_content": nested.get("page_content", ""),
            "metadata": nested.get("metadata", {}),
        }

    return {"page_content": str(chunk), "metadata": {}}

