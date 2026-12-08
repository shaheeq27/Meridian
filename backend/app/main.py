from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.history import router as history_router
from app.api.routes.observations import router as observations_router
from app.api.routes.verification import router as verification_router
from app.api.routes.weather import router as weather_router
from app.core.config import get_settings
from app.core.dependencies import get_http_client
from app.data.database import (
    create_async_engine_from_url,
    create_session_factory,
    get_db_session,
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage shared HTTP client and lazy async database engine lifecycle."""
    settings = get_settings()
    db_engine = create_async_engine_from_url(settings.database_url)
    app.state.db_engine = db_engine
    app.state.db_session_factory = create_session_factory(db_engine)

    async with httpx.AsyncClient(timeout=settings.http_timeout_seconds) as client:
        app.state.http_client = client
        try:
            yield
        finally:
            await db_engine.dispose()


def create_app() -> FastAPI:
    """Construct and configure the Meridian FastAPI application."""
    settings = get_settings()
    application = FastAPI(
        title="Meridian API",
        description="Hybrid AI–NWP Weather Forecasting Platform",
        version="0.1.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(weather_router)
    application.include_router(history_router)
    application.include_router(observations_router)
    application.include_router(verification_router)

    @application.get("/")
    async def root():
        return {
            "name": "Meridian",
            "message": "Weather intelligence system is running.",
            "version": "0.1.0",
        }

    @application.get("/health")
    async def health_check():
        return {
            "status": "healthy",
            "service": "meridian-backend",
        }

    return application


app = create_app()

__all__ = ["app", "create_app", "get_db_session", "get_http_client"]
