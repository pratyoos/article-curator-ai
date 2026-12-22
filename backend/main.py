"""Main FastAPI application for backend service."""

from contextlib import asynccontextmanager
from typing import Any, Dict
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from backend.config import settings
from backend.rag_service import preload, rag_query, state
from backend.schemas import QueryRequest, QueryResponse
from article_curator.utils.logger import get_logger

logger = get_logger("backend.main")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Lifespan context manager to handle startup preloading."""
    try:
        preload()
    except Exception as exc:
        logger.error("Failed to preload pipeline during startup: %s", exc)
    yield


app = FastAPI(title=settings.server.app_title, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> Dict[str, Any]:
    """Root endpoint returning service status and device telemetry."""
    return {
        "message": "RAG API is running",
        "device": state.device,
        "is_ready": state.is_ready,
        "startup_timing": state.startup_timing,
    }


@app.post("/query", response_model=QueryResponse)
def query(payload: QueryRequest) -> QueryResponse:
    """Execute a query against the RAG service."""
    if not state.is_ready:
        logger.warning("Received query while model is still loading.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded yet. Please retry shortly.",
        )

    try:
        result = rag_query(payload.question, k=payload.k)
        return QueryResponse(**result)
    except Exception as exc:
        logger.error("Query failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query execution failed: {str(exc)}",
        ) from exc
