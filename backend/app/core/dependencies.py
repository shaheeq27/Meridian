from typing import Any

import httpx
from fastapi import Request

from app.core.cache import TTLCache
from app.models.weather import ForecastResponse, GeocodeResponse


def get_http_client(request: Request) -> httpx.AsyncClient:
    """Provide the shared AsyncClient stored on FastAPI app state."""
    return request.app.state.http_client


def get_forecast_cache(request: Request) -> TTLCache[tuple[Any, ...], Any] | None:
    """Provide the app-scoped forecast TTL cache if initialized in lifespan."""
    return getattr(request.app.state, "forecast_cache", None)


def get_geocode_cache(request: Request) -> TTLCache[tuple[Any, ...], GeocodeResponse] | None:
    """Provide the app-scoped geocode TTL cache if initialized in lifespan."""
    return getattr(request.app.state, "geocode_cache", None)
