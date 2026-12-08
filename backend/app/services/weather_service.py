from datetime import datetime, timezone

import httpx

from app.core.config import (
    BLENDING_METHOD,
    FORECAST_MODELS,
    MODEL_PRIORS,
    WEATHER_VARIABLES,
    Settings,
)
from app.forecasting.blending import blend_variable
from app.models.weather import ForecastResponse, VariableForecast, VariableMetadata
from app.services.http_client import (
    extract_daily_object,
    fetch_open_meteo_json,
    normalize_numeric_series,
    normalize_optional_float,
    normalize_optional_str,
)


class WeatherService:
    """Service for retrieving and blending multi-model weather forecasts via Open-Meteo."""

    _SERVICE_NAME = "Open-Meteo Forecast"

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
            service_name=self._SERVICE_NAME,
        )

        daily, dates = extract_daily_object(payload, self._SERVICE_NAME)
        elevation = normalize_optional_float(payload.get("elevation"), "elevation", self._SERVICE_NAME)
        tz_name = normalize_optional_str(payload.get("timezone"), "timezone", self._SERVICE_NAME)

        variables: dict[str, VariableForecast] = {}
        for var in WEATHER_VARIABLES:
            model_predictions: dict[str, list[float | None]] = {}
            for model in FORECAST_MODELS:
                series_key = f"{var.api_key}_{model.id}"
                model_predictions[model.id] = normalize_numeric_series(
                    raw_series=daily.get(series_key),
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
