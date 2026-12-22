"""RAG service layer for the backend API."""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure src/ is on sys.path
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from article_curator.config.settings import settings
from article_curator.pipeline import QueryResult, RAGPipeline, get_pipeline
from article_curator.utils.device import get_optimal_device, get_optimal_torch_dtype
from article_curator.utils.logger import get_logger

logger = get_logger("backend.rag_service")


class AppState:
    """State holder maintaining reference to loaded models and pipeline components."""

    def __init__(self) -> None:
        self.device: str = get_optimal_device()
        self.model_dtype = get_optimal_torch_dtype(self.device)
        self.pipeline: Optional[RAGPipeline] = None
        self.startup_timing: Dict[str, float] = {}

    @property
    def is_ready(self) -> bool:
        """Return True if pipeline is loaded and ready to serve queries."""
        return self.pipeline is not None


state = AppState()


def preload(use_mock: bool = False) -> Dict[str, float]:
    """Preload models, index, and document chunks into memory.

    Args:
        use_mock: Whether to load offline mock models for verification.

    Returns:
        Timing dictionary of the preload stage.
    """
    logger.info("Preloading RAG service on device: %s", state.device)
    state.pipeline = get_pipeline(use_mock=use_mock)
    state.startup_timing = {"status": 1.0}
    logger.info("RAG service preloaded successfully.")
    return state.startup_timing


def rag_query(question: str, k: int = 3) -> Dict[str, Any]:
    """Execute a query against the loaded pipeline.

    Args:
        question: User query string.
        k: Number of context chunks to retrieve.

    Returns:
        Dictionary conforming to QueryResponse schema.
    """
    if state.pipeline is None:
        raise RuntimeError("RAG Pipeline is not loaded yet.")

    result: QueryResult = state.pipeline.query(question, top_k=k)
    return result.to_dict()
