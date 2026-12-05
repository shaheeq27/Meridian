from datetime import datetime, timezone
import math
from typing import Any

import httpx

from app.core.config import (
    BLENDING_METHOD,
    FORECAST_MODELS,
    MODEL_PRIORS,
    WEATHER_VARIABLES,
    Settings,
)
from app.core.exceptions import MalformedUpstreamResponseError
from app.forecasting.blending import blend_variable
from app.models.weather import ForecastResponse, VariableForecast, VariableMetadata
from app.services.http_client import fetch_open_meteo_json


def _is_valid_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _normalize_optional_float(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    if not _is_valid_number(value):
        raise MalformedUpstreamResponseError(f"Expected numeric '{field_name}' in forecast payload.")
    return float(value)


def _normalize_optional_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise MalformedUpstreamResponseError(f"Expected string '{field_name}' in forecast payload.")
    return value


def _normalize_model_series(
    raw_series: Any,
    expected_length: int,
    series_key: str,
) -> list[float | None]:
    if raw_series is None:
        return [None] * expected_length

    if not isinstance(raw_series, list):
        raise MalformedUpstreamResponseError(f"Expected list for '{series_key}' in 'daily'.")

    if len(raw_series) != expected_length:
        raise MalformedUpstreamResponseError(
            f"Series '{series_key}' length ({len(raw_series)}) does not match 'daily.time' ({expected_length})."
        )

    normalized: list[float | None] = []
    for item in raw_series:
        if item is None:
            normalized.append(None)
        elif _is_valid_number(item):
            normalized.append(float(item))
        else:
            raise MalformedUpstreamResponseError(
                f"Invalid value {item!r} in series '{series_key}'."
            )
    return normalized


class WeatherService:
    """Service for retrieving and blending multi-model weather forecasts via Open-Meteo."""

    def __init__(self, client: httpx.AsyncClient, settings: Settings) -> None:
        self._client = client
        self._settings = settings

    async def get_forecast(
        self,
        latitude: float,
        longitude: float,
        forecast_days: int = 7,
    ) -> ForecastResponse:
        """Fetch multi-model daily forecasts and compute the consensus baseline blend."""
        payload = await fetch_open_meteo_json(
            client=self._client,
            url=self._settings.open_meteo_forecast_url,
            params={
                "latitude": latitude,
                "longitude": longitude,
                "daily": ",".join(var.api_key for var in WEATHER_VARIABLES),
                "models": ",".join(model.id for model in FORECAST_MODELS),
                "timezone": "auto",
                "forecast_days": forecast_days,
            },
            timeout_seconds=self._settings.http_timeout_seconds,
            service_name="Open-Meteo Forecast",
        )

        daily = payload.get("daily")
        if not isinstance(daily, dict):
            raise MalformedUpstreamResponseError("Open-Meteo Forecast payload is missing 'daily' object.")

        raw_dates = daily.get("time")
        if not isinstance(raw_dates, list) or not raw_dates or not all(
            isinstance(item, str) and item for item in raw_dates
        ):
            raise MalformedUpstreamResponseError(
                "Open-Meteo Forecast 'daily.time' must be a non-empty list of date strings."
            )

        dates: list[str] = list(raw_dates)
        elevation = _normalize_optional_float(payload.get("elevation"), "elevation")
        tz_name = _normalize_optional_str(payload.get("timezone"), "timezone")

        variables: dict[str, VariableForecast] = {}
        for var in WEATHER_VARIABLES:
            model_predictions: dict[str, list[float | None]] = {}
            for model in FORECAST_MODELS:
                series_key = f"{var.api_key}_{model.id}"
                raw_series = daily.get(series_key)
                model_predictions[model.id] = _normalize_model_series(
                    raw_series=raw_series,
                    expected_length=len(dates),
                    series_key=series_key,
                )

            weights, blended_points = blend_variable(
                dates=dates,
                model_predictions=model_predictions,
                priors=MODEL_PRIORS,
            )

            variables[var.id] = VariableForecast(
                variable=VariableMetadata(
                    id=var.id,
                    api_key=var.api_key,
                    label=var.label,
                    unit=var.unit,
                ),
                weights=weights,
                models=model_predictions,
                blended=blended_points,
            )

        return ForecastResponse(
            latitude=latitude,
            longitude=longitude,
            elevation=elevation,
            timezone=tz_name,
            retrieved_at=datetime.now(timezone.utc),
            forecast_days=len(dates),
            dates=dates,
            blending_method=BLENDING_METHOD,
            variables=variables,
        )
