"""Preprocessing script for cleaning raw crawled Wikipedia and Guardian articles."""

import json
import sys
from pathlib import Path
from typing import List, Optional

# Ensure src/ is on sys.path
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from article_curator.ingestion.preprocessor import clean_article_text
from article_curator.utils.logger import configure_logging, get_logger

logger = get_logger("webcontents.preprocessing")


def preprocess_file(file_path: Path) -> Optional[Path]:
    """Clean a single raw JSON article file and write to [stem]_cleaned.json.

    Args:
        file_path: Path to raw JSON file.

    Returns:
        Path to cleaned output file if successful, None otherwise.
    """
    if not file_path.exists():
        logger.warning("Target file does not exist: %s", file_path)
        return None

    logger.info("Processing file: %s", file_path.name)
    try:
        with file_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        logger.error("Failed to load JSON from %s: %s", file_path, exc)
        return None

    if not isinstance(data, list):
        data = [data]

    cleaned_articles = []
    for item in data:
        if not isinstance(item, dict):
            continue

        raw_text = item.get("content") or item.get("text") or ""
        cleaned = clean_article_text(raw_text)

        cleaned_articles.append({
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "text": cleaned,
        })

    out_name = f"{file_path.stem}_cleaned.json"
    out_path = file_path.parent / out_name

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(cleaned_articles, f, ensure_ascii=False, indent=2)

    logger.info("Saved %d cleaned articles to %s", len(cleaned_articles), out_name)
    return out_path


def main(target_files: Optional[List[str]] = None) -> None:
    """Preprocess specified files or all uncleaned json files in webcontents directory."""
    configure_logging(level="INFO")
    current_dir = Path(__file__).parent

    files_to_process: List[Path] = []
    if target_files:
        files_to_process = [Path(f) for f in target_files]
    else:
        for p in current_dir.glob("*.json"):
            if not p.name.endswith("_cleaned.json") and "package" not in p.name:
                files_to_process.append(p)

    if not files_to_process:
        logger.info("No JSON files found to preprocess in %s", current_dir)
        return

    logger.info("Found %d files to preprocess", len(files_to_process))
    for p in files_to_process:
        preprocess_file(p)


if __name__ == "__main__":
    files = sys.argv[1:] if len(sys.argv) > 1 else None
    main(files)
