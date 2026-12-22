"""Utilities module for logging, device management, and serialization."""

from article_curator.utils.device import get_optimal_device, get_optimal_torch_dtype
from article_curator.utils.logger import configure_logging, get_logger
from article_curator.utils.serialization import (
    CompatDocument,
    extract_chunk_payload,
    safe_dump_pickle,
    safe_load_pickle,
)

__all__ = [
    "configure_logging",
    "get_logger",
    "get_optimal_device",
    "get_optimal_torch_dtype",
    "CompatDocument",
    "extract_chunk_payload",
    "safe_dump_pickle",
    "safe_load_pickle",
]

