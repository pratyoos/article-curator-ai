"""Root FastAPI entry point for Article Curator AI."""

import uvicorn
from article_curator.api import app
from article_curator.config.settings import settings
from article_curator.utils.logger import configure_logging

configure_logging(level=settings.server.log_level)

if __name__ == "__main__":
    uvicorn.run(
        app,
        host=settings.server.host,
        port=settings.server.port,
    )
