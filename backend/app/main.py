import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import asyncpg
import httpx
from fastapi import Depends, FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.routes.history import router as history_router
from app.api.routes.observations import router as observations_router
from app.api.routes.verification import router as verification_router
from app.api.routes.weather import router as weather_router
from app.core.cache import TTLCache
from app.core.config import Settings, get_settings
from app.core.dependencies import (
    get_forecast_cache,
    get_geocode_cache,
    get_http_client,
)
from app.data.database import (
    create_async_engine_from_url,
    create_session_factory,
    get_db_session,
    get_optional_db_session,
)
from app.forecasting.adaptive_weighting import DEFAULT_ARTIFACTS_DIR

_ARTIFACT_FILENAMES: dict[str, str] = {
    "adaptive_simplex_ml": "adaptive_simplex_ml.joblib",
    "hist_gbr_ml": "hist_gbr_ml.joblib",
    "uncertainty_calibrator": "uncertainty_calibrator.joblib",
    "metrics_report": "metrics_report.json",
    "uncertainty_report": "uncertainty_report.json",
}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage shared HTTP client, app-scoped TTL caches, and lazy async DB lifecycle."""
    settings = get_settings()
    db_engine = create_async_engine_from_url(settings.database_url)
    app.state.db_engine = db_engine
    app.state.db_session_factory = create_session_factory(db_engine)
    app.state.forecast_cache = TTLCache(
        ttl_seconds=settings.forecast_cache_ttl_seconds,
        max_entries=settings.cache_max_entries,
    )
    app.state.geocode_cache = TTLCache(
        ttl_seconds=settings.geocode_cache_ttl_seconds,
        max_entries=settings.cache_max_entries,
    )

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
            "version": application.version,
        }

    @application.get("/health")
    async def health_check():
        return {
            "status": "healthy",
            "service": "meridian-backend",
        }

    @application.get("/health/ready")
    async def readiness_check(
        settings: Annotated[Settings, Depends(get_settings)],
        db_session: Annotated[AsyncSession | None, Depends(get_optional_db_session)],
    ):
        db_status = "unavailable"
        if db_session is not None:
            try:
                await asyncio.wait_for(db_session.execute(text("SELECT 1")), timeout=1.5)
                db_status = "connected"
            except (SQLAlchemyError, asyncpg.PostgresError, OSError, TimeoutError):
                db_status = "unavailable"

        artifacts_dir = (
            Path(settings.adaptive_artifacts_dir)
            if settings.adaptive_artifacts_dir
            else DEFAULT_ARTIFACTS_DIR
        )
        artifacts = {
            key: (artifacts_dir / filename).is_file()
            for key, filename in _ARTIFACT_FILENAMES.items()
        }
        all_artifacts_ok = all(artifacts.values())
        overall_status = (
            "ready" if (all_artifacts_ok and db_status == "connected") else "degraded"
        )
        http_status = (
            status.HTTP_200_OK
            if all_artifacts_ok
            else status.HTTP_503_SERVICE_UNAVAILABLE
        )
        return JSONResponse(
            status_code=http_status,
            content={
                "status": overall_status,
                "service": "meridian-backend",
                "version": application.version,
                "database": db_status,
                "artifacts": artifacts,
            },
        )

    return application


app = create_app()

__all__ = [
    "app",
    "create_app",
    "get_db_session",
    "get_forecast_cache",
    "get_geocode_cache",
    "get_http_client",
]
