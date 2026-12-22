"""FastAPI service exposing RESTful endpoints for Article Curator AI."""

from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from article_curator.config.settings import settings
from article_curator.pipeline import QueryResult, RAGPipeline, get_pipeline
from article_curator.utils.device import get_optimal_device
from article_curator.utils.logger import get_logger

logger = get_logger("api")


class QueryRequest(BaseModel):
    """Payload schema for RAG search query."""

    question: str = Field(..., min_length=1, description="User search query or question")
    k: int = Field(
        default=settings.retrieval.default_top_k,
        ge=settings.retrieval.min_top_k,
        le=settings.retrieval.max_top_k,
        description="Number of context chunks to retrieve",
    )


class TimingPayload(BaseModel):
    """Performance timing profile for a query execution."""

    retrieval_seconds: float
    generation_seconds: float
    total_seconds: float


class QueryResponse(BaseModel):
    """Full response schema returned to clients and the chatbot UI."""

    question: str
    answer: str
    sources: List[str]
    timing: TimingPayload


class HealthResponse(BaseModel):
    """System health check and diagnostic status."""

    status: str
    app_title: str
    device: str
    index_vectors: int
    chunks_count: int


def create_app(pipeline: Optional[RAGPipeline] = None) -> FastAPI:
    """Create and configure a production FastAPI application.

    Args:
        pipeline: Optional pre-constructed RAGPipeline instance.

    Returns:
        Configured FastAPI application.
    """
    app_pipeline = pipeline

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal app_pipeline
        logger.info("Initializing RAG service on startup...")
        if app_pipeline is None:
            try:
                app_pipeline = get_pipeline()
                logger.info("RAG system initialized successfully.")
            except Exception as exc:
                logger.error("Failed to initialize RAG pipeline during startup: %s", exc)
        yield
        logger.info("Shutting down RAG service.")

    app = FastAPI(
        title=settings.server.app_title,
        description="Production Retrieval-Augmented Generation API for article curation.",
        version="1.0.0",
        lifespan=lifespan,
    )

    # Enable CORS for web UI access
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_model=Dict[str, Any])
    def root() -> Dict[str, Any]:
        """Root status endpoint returning deployment overview."""
        index_vectors = 0
        chunks_count = 0
        if app_pipeline is not None:
            index_vectors = app_pipeline.retriever.vector_store.total_vectors
            chunks_count = len(app_pipeline.retriever.chunks)

        return {
            "message": "Article Curator AI RAG API is running",
            "app_title": settings.server.app_title,
            "device": get_optimal_device(),
            "index_vectors": index_vectors,
            "chunks_count": chunks_count,
        }

    @app.get("/health", response_model=HealthResponse)
    def health_check() -> HealthResponse:
        """Health check probe endpoint for Kubernetes / Docker monitoring."""
        is_ready = app_pipeline is not None
        index_vectors = (
            app_pipeline.retriever.vector_store.total_vectors if is_ready else 0
        )
        chunks_count = len(app_pipeline.retriever.chunks) if is_ready else 0

        return HealthResponse(
            status="healthy" if is_ready else "initializing",
            app_title=settings.server.app_title,
            device=get_optimal_device(),
            index_vectors=index_vectors,
            chunks_count=chunks_count,
        )

    @app.post("/query", response_model=QueryResponse)
    def handle_query(payload: QueryRequest) -> QueryResponse:
        """Process a question through the RAG pipeline."""
        if app_pipeline is None:
            logger.error("Query received but RAG pipeline is not loaded.")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="RAG pipeline is not loaded yet. Please try again shortly.",
            )

        try:
            result: QueryResult = app_pipeline.query(payload.question, top_k=payload.k)
            return QueryResponse(
                question=result.question,
                answer=result.answer,
                sources=result.sources,
                timing=TimingPayload(**result.timing),
            )
        except Exception as exc:
            logger.error("Error executing query: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Query execution failed: {str(exc)}",
            ) from exc

    return app


# Default app instance for ASGI servers
app = create_app()

