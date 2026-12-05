from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.weather import router as weather_router
from app.core.config import get_settings
from app.core.dependencies import get_http_client


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage shared HTTP client lifecycle across application startup and shutdown."""
    settings = get_settings()
    async with httpx.AsyncClient(timeout=settings.http_timeout_seconds) as client:
        app.state.http_client = client
        yield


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

__all__ = ["app", "create_app", "get_http_client"]
