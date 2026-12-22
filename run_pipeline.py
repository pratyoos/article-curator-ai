#!/usr/bin/env python3
"""Article Curator AI: Pipeline Orchestrator.

Manages execution of end-to-end pipeline stages from web scraping to RAG queries.
"""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
WEBCONTENTS_DIR = ROOT_DIR / "webcontents"
RAG_DIR = ROOT_DIR / "RAG_pipeline"

# Ensure src/ is on sys.path
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from article_curator.utils.logger import configure_logging, get_logger

logger = get_logger("orchestrator")


def run_command(command: str, cwd: Optional[Path] = None, timeout: Optional[int] = None) -> bool:
    """Execute a shell command with error capture and logging."""
    cwd_path = str(cwd or ROOT_DIR)
    logger.info("Executing: %s (cwd=%s)", command, cwd_path)
    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=cwd_path,
            timeout=timeout,
            capture_output=False,
        )
        if result.returncode == 0:
            logger.info("Command completed successfully.")
            return True
        logger.error("Command exited with code %d", result.returncode)
        return False
    except subprocess.TimeoutExpired:
        logger.warning("Command timed out after %ds", timeout)
        return True
    except Exception as exc:
        logger.error("Failed executing command: %s", exc)
        return False


class PipelineRunner:
    """Orchestrates individual and full-stage pipeline workflows."""

    def __init__(self, python_bin: Optional[str] = None) -> None:
        self.py = python_bin or sys.executable

    def scrape(self) -> bool:
        """Run Scrapy spiders to collect fresh articles."""
        logger.info("=== Stage 1: Web Scraping ===")
        spiders = [
            "wikipedia_history",
            "wikipedia_science",
            "wikipedia_philosophy",
            "wikipedia_linguistics",
            "wikipedia_mathematics",
            "theguardian",
        ]
        success = True
        for sp in spiders:
            logger.info("Running spider: %s", sp)
            if not run_command(f"scrapy crawl {sp}", cwd=WEBCONTENTS_DIR, timeout=300):
                logger.warning("Spider %s finished with errors or timed out.", sp)
        return success

    def preprocess(self) -> bool:
        """Clean raw scraped articles."""
        logger.info("=== Stage 2: Data Preprocessing ===")
        cmd = f"{self.py} preprocessing.py"
        return run_command(cmd, cwd=WEBCONTENTS_DIR)

    def chunk(self) -> bool:
        """Segment cleaned documents into overlapping semantic chunks."""
        logger.info("=== Stage 3: Document Chunking ===")
        cmd = f"{self.py} chunking.py"
        return run_command(cmd, cwd=RAG_DIR)

    def embed(self) -> bool:
        """Generate vector embeddings for all chunks."""
        logger.info("=== Stage 4: Embedding Generation ===")
        cmd = f"{self.py} embeddings.py"
        return run_command(cmd, cwd=RAG_DIR)

    def vectordb(self) -> bool:
        """Construct FAISS vector similarity index."""
        logger.info("=== Stage 5: Vector Index Construction ===")
        cmd = f"{self.py} vector_db.py"
        return run_command(cmd, cwd=RAG_DIR)

    def query(self, question: Optional[str] = None) -> bool:
        """Run verification query against the pipeline."""
        logger.info("=== Stage 6: RAG Query Verification ===")
        q = f'"{question}"' if question else ""
        cmd = f"{self.py} query_testing.py {q}"
        return run_command(cmd, cwd=RAG_DIR)

    def full(self) -> bool:
        """Run the complete pipeline end-to-end."""
        logger.info("=== Running Full Pipeline End-to-End ===")
        stages = [
            ("Preprocess", self.preprocess),
            ("Chunk", self.chunk),
            ("Embed", self.embed),
            ("VectorDB", self.vectordb),
            ("Query", self.query),
        ]
        for name, step in stages:
            logger.info("Starting stage: %s", name)
            if not step():
                logger.error("Pipeline failed at stage: %s", name)
                return False
        logger.info("Full pipeline completed successfully.")
        return True


def show_menu(runner: PipelineRunner) -> None:
    """Display interactive CLI menu."""
    while True:
        print("\n" + "=" * 50)
        print("Article Curator AI: Pipeline Menu")
        print("=" * 50)
        print("1. Run Full Pipeline (preprocess -> chunk -> embed -> vectordb -> query)")
        print("2. Web Scraping (Scrapy)")
        print("3. Data Preprocessing")
        print("4. Document Chunking")
        print("5. Generate Embeddings")
        print("6. Build Vector Database")
        print("7. Test Queries")
        print("8. Exit")
        print("=" * 50)

        choice = input("Select an option (1-8): ").strip()
        if choice == "1":
            runner.full()
        elif choice == "2":
            runner.scrape()
        elif choice == "3":
            runner.preprocess()
        elif choice == "4":
            runner.chunk()
        elif choice == "5":
            runner.embed()
        elif choice == "6":
            runner.vectordb()
        elif choice == "7":
            q = input("Enter query (or press Enter for default): ").strip()
            runner.query(q if q else None)
        elif choice == "8":
            print("Exiting pipeline menu.")
            break
        else:
            print("Invalid option. Please choose between 1 and 8.")


def main() -> None:
    """Main CLI entrypoint."""
    configure_logging(level="INFO")

    parser = argparse.ArgumentParser(
        description="Article Curator AI Pipeline Orchestrator",
    )
    parser.add_argument(
        "stage",
        nargs="?",
        choices=["full", "scrape", "preprocess", "chunk", "embed", "vectordb", "query"],
        help="Pipeline stage to execute (if omitted, opens interactive menu)",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Custom query string when stage is 'query'",
    )

    args = parser.parse_args()
    runner = PipelineRunner()

    if not args.stage:
        show_menu(runner)
    elif args.stage == "full":
        runner.full()
    elif args.stage == "scrape":
        runner.scrape()
    elif args.stage == "preprocess":
        runner.preprocess()
    elif args.stage == "chunk":
        runner.chunk()
    elif args.stage == "embed":
        runner.embed()
    elif args.stage == "vectordb":
        runner.vectordb()
    elif args.stage == "query":
        runner.query(args.query)


if __name__ == "__main__":
    main()
