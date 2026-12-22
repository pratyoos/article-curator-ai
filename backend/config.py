"""Configuration re-exports and adapter for the backend API service."""

import sys
from pathlib import Path

# Ensure src/ is on sys.path
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from article_curator.config.settings import Settings, settings

__all__ = ["Settings", "settings"]
