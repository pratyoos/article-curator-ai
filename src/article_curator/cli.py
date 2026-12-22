"""Command-line interface for Article Curator AI."""

import argparse
import sys
from pathlib import Path
from article_curator.config.settings import settings
from article_curator.pipeline import RAGPipeline, get_pipeline
from article_curator.utils.logger import configure_logging, get_logger

logger = get_logger("cli")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="article-curator",
        description="Article Curator AI: Modular Production RAG Pipeline",
    )
    parser.add_argument(
        "--log-level",
        default=settings.server.log_level,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Command: query
    query_parser = subparsers.add_parser("query", help="Ask a question using the RAG pipeline")
    query_parser.add_argument("question", type=str, help="Question to ask")
    query_parser.add_argument(
        "-k", "--top-k",
        type=int,
        default=settings.retrieval.default_top_k,
        help="Number of context chunks to retrieve",
    )
    query_parser.add_argument(
        "--mock",
        action="store_true",
        help="Use lightweight offline mock models",
    )

    # Command: ingest
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents and build vector index")
    ingest_parser.add_argument(
        "--data-dir",
        type=str,
        default=settings.ingestion.cleaned_data_dir,
        help="Directory containing cleaned article JSON files",
    )
    ingest_parser.add_argument(
        "--index-out",
        type=str,
        default=settings.vector_db.vector_db_file,
        help="Path where FAISS index will be saved",
    )
    ingest_parser.add_argument(
        "--chunks-out",
        type=str,
        default=settings.vector_db.chunks_file,
        help="Path where chunks pickle will be saved",
    )
    ingest_parser.add_argument(
        "--mock",
        action="store_true",
        help="Use mock embedder for fast indexing verification",
    )

    # Command: serve
    serve_parser = subparsers.add_parser("serve", help="Run the FastAPI REST server")
    serve_parser.add_argument(
        "--host",
        type=str,
        default=settings.server.host,
        help="Host interface to bind",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=settings.server.port,
        help="Port number to bind",
    )
    serve_parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development",
    )

    return parser


def main() -> None:
    """CLI execution entrypoint."""
    parser = build_parser()
    args = parser.parse_args()

    configure_logging(level=args.log_level)

    if not args.command:
        parser.print_help()
        sys.exit(0)

    if args.command == "query":
        logger.info("Executing query command: %r", args.question)
        pipeline = get_pipeline(use_mock=args.mock)
        result = pipeline.query(args.question, top_k=args.top_k)

        print("\n" + "=" * 60)
        print(f"Question: {result.question}")
        print("=" * 60)
        print(f"Answer:\n{result.answer}\n")
        print("Sources:")
        for idx, src in enumerate(result.sources, 1):
            print(f"  [{idx}] {src}")
        print("-" * 60)
        print(
            f"Timing: Retrieval: {result.timing.get('retrieval_seconds', 0.0):.2f}s | "
            f"Generation: {result.timing.get('generation_seconds', 0.0):.2f}s | "
            f"Total: {result.timing.get('total_seconds', 0.0):.2f}s"
        )
        print("=" * 60 + "\n")

    elif args.command == "ingest":
        logger.info("Starting ingestion workflow from directory: %s", args.data_dir)
        data_path = Path(args.data_dir)
        idx_path = Path(args.index_out)
        chk_path = Path(args.chunks_out)

        RAGPipeline.build_from_documents(
            documents_dir=data_path,
            output_index_path=idx_path,
            output_chunks_path=chk_path,
            use_mock=args.mock,
        )
        logger.info("Ingestion completed successfully.")

    elif args.command == "serve":
        import uvicorn

        logger.info("Starting API server on %s:%d", args.host, args.port)
        uvicorn.run(
            "article_curator.api:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )


if __name__ == "__main__":
    main()

