from collections.abc import Awaitable
from typing import Annotated, Any, TypeVar

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.cache import TTLCache
from app.core.config import (
    BLENDING_METHOD,
    FORECAST_MODELS,
    WEATHER_PROVIDER,
    WEATHER_VARIABLES,
    Settings,
    get_settings,
)
from app.core.dependencies import (
    get_forecast_cache,
    get_geocode_cache,
    get_http_client,
)
from app.core.exceptions import (
    MalformedUpstreamResponseError,
    UpstreamServiceError,
    UpstreamTimeoutError,
)
from app.data.database import get_optional_db_session
from app.models.weather import (
    ForecastBlendingMethod,
    ForecastResponse,
    GeocodeResponse,
    ModelMetadata,
    ModelsCatalogResponse,
    VariableMetadata,
)
from app.services.geocoding_service import GeocodingService
from app.services.weather_service import WeatherService

router = APIRouter(prefix="/api/v1/weather", tags=["weather"])

_T = TypeVar("_T")


async def _execute_upstream(call: Awaitable[_T]) -> _T:
    try:
        return await call
    except UpstreamTimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc)) from exc
    except (UpstreamServiceError, MalformedUpstreamResponseError) as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.get("/models", response_model=ModelsCatalogResponse)
async def list_models(
    settings: Annotated[Settings, Depends(get_settings)],
) -> ModelsCatalogResponse:
    """Return supported NWP/AI forecast models, variables, and baseline blending metadata."""
    return ModelsCatalogResponse(
        provider=WEATHER_PROVIDER,
        default_forecast_days=settings.default_forecast_days,
        blending_method=BLENDING_METHOD,
        models=[
            ModelMetadata(
                id=model.id,
                name=model.name,
                category=model.category,
                prior_weight=model.prior_weight,
            )
            for model in FORECAST_MODELS
        ],
        variables=[
            VariableMetadata(
                id=var.id,
                api_key=var.api_key,
                label=var.label,
                unit=var.unit,
            )
            for var in WEATHER_VARIABLES
        ],
    )


@router.get("/geocode", response_model=GeocodeResponse)
async def geocode_location(
    http_client: Annotated[httpx.AsyncClient, Depends(get_http_client)],
    settings: Annotated[Settings, Depends(get_settings)],
    geocode_cache: Annotated[TTLCache[tuple[Any, ...], GeocodeResponse] | None, Depends(get_geocode_cache)],
    name: str = Query(..., min_length=2, max_length=120),
    count: int = Query(6, ge=1, le=10),
    language: str = Query("en", min_length=2, max_length=10),
) -> GeocodeResponse:
    """Search geographical locations using the configured geocoding provider."""
    if len(name.strip()) < 2:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Query parameter 'name' must contain at least 2 non-whitespace characters.",
        )

    service = GeocodingService(client=http_client, settings=settings, cache=geocode_cache)
    return await _execute_upstream(service.search(name=name, count=count, language=language))


@router.get("/forecast", response_model=ForecastResponse)
async def get_forecast(
    http_client: Annotated[httpx.AsyncClient, Depends(get_http_client)],
    settings: Annotated[Settings, Depends(get_settings)],
    db_session: Annotated[AsyncSession | None, Depends(get_optional_db_session)],
    forecast_cache: Annotated[TTLCache[tuple[Any, ...], ForecastResponse] | None, Depends(get_forecast_cache)],
    latitude: float = Query(..., ge=-90.0, le=90.0),
    longitude: float = Query(..., ge=-180.0, le=180.0),
    forecast_days: int = Query(7, ge=1, le=16),
    blending_method: ForecastBlendingMethod = Query(BLENDING_METHOD),
    include_intelligence: bool = Query(True),
) -> ForecastResponse:
    """Fetch multi-model weather forecasts and compute consensus or adaptive ML output."""
    service = WeatherService(client=http_client, settings=settings, cache=forecast_cache)
    try:
        return await _execute_upstream(
            service.get_forecast(
                latitude=latitude,
                longitude=longitude,
                forecast_days=forecast_days,
                blending_method=blending_method,
                include_intelligence=include_intelligence,
                db_session=db_session,
            )
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Adaptive ML model artifacts for '{blending_method}' are unavailable.",
        ) from exc
