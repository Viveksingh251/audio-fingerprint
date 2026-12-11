"""FastAPI application factory.

Run locally:
    uvicorn afshazam.api.main:app --reload
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ..config import get_settings
from ..database.session import dispose
from ..logging_setup import configure_logging, get_logger
from .middleware import APIKeyMiddleware, RateLimitMiddleware, RequestIDMiddleware
from .routes import router

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Configure logging at startup; release the DB engine on shutdown."""
    configure_logging()
    settings = get_settings()
    logger.info("startup", extra={
        "app_env": settings.app_env,
        "database": settings.effective_database_url.split("://")[0],
        "sample_rate": settings.sample_rate,
        "n_fft": settings.n_fft,
        "hop_length": settings.hop_length,
    })
    yield
    dispose()
    logger.info("shutdown complete")


def create_app() -> FastAPI:
    """Build the FastAPI app with routes, metadata and logging configured."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
        description=(
            "Music recognition API. Index audio files, then recognize short "
            "snippets via spectrogram-peak fingerprint matching."
        ),
    )
    # Order matters: Starlette runs the LAST-added middleware first.
    # Desired chain: CORS → RequestID → APIKey (resolves key id) →
    # RateLimit (uses per-key budgets) → routes. So APIKey is added last.
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(RateLimitMiddleware)
    app.add_middleware(APIKeyMiddleware)
    app.add_middleware(
        CORSMiddleware,
        # Comma-separated list in CORS_ORIGINS; "*" allows any origin (dev only).
        allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
        allow_credentials=settings.cors_origins != "*",
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()
