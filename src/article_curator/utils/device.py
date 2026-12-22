"""Device and hardware acceleration utilities."""

from typing import Optional
from article_curator.utils.logger import get_logger

logger = get_logger("utils.device")


def get_optimal_device(preference: Optional[str] = None) -> str:
    """Determine the optimal compute device available.

    Args:
        preference: Optional explicit device string ('cuda', 'mps', 'cpu', 'auto').

    Returns:
        String identifier for the chosen device ('cuda', 'mps', or 'cpu').
    """
    if preference and preference.lower() != "auto":
        return preference.lower()

    try:
        import torch

        if torch.cuda.is_available():
            logger.info("CUDA detected: Using CUDA GPU acceleration")
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            logger.info("Apple Silicon detected: Using MPS acceleration")
            return "mps"
    except (ImportError, Exception) as exc:
        logger.debug("Torch device detection skipped or failed: %s", exc)

    logger.info("No GPU accelerator detected: Defaulting to CPU")
    return "cpu"


def get_optimal_torch_dtype(device: str):
    """Determine the recommended torch dtype for the selected device.

    Args:
        device: Device string ('cuda', 'mps', 'cpu').

    Returns:
        Recommended torch dtype (torch.float16, torch.bfloat16, or torch.float32).
    """
    try:
        import torch

        if device.startswith("cuda"):
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                return torch.bfloat16
            return torch.float16
        if device.startswith("mps"):
            return torch.float16
        return torch.float32
    except (ImportError, Exception):
        return None

