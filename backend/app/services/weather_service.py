from datetime import date, datetime, timezone
from pathlib import Path

import httpx

from app.core.config import (
    BLENDING_METHOD,
    FORECAST_MODELS,
    MODEL_PRIORS,
    WEATHER_VARIABLES,
    Settings,
)
from app.forecasting.adaptive_weighting import (
    blend_with_adaptive_artifact,
    load_adaptive_model,
)
from app.forecasting.blending import blend_variable
from app.forecasting.uncertainty import load_uncertainty_calibrator
from app.models.weather import (
    ForecastBlendingMethod,
    ForecastResponse,
    VariableForecast,
    VariableMetadata,
)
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
        blending_method: ForecastBlendingMethod = BLENDING_METHOD,
    ) -> ForecastResponse:
        """Fetch multi-model daily forecasts and compute consensus or adaptive ML output."""
        artifacts_dir = (
            Path(self._settings.adaptive_artifacts_dir)
            if self._settings.adaptive_artifacts_dir
            else None
        )
        adaptive_models = None
        if blending_method != BLENDING_METHOD:
            adaptive_models = load_adaptive_model(
                blending_method,
                artifacts_dir=artifacts_dir,
            )
        calibrator = load_uncertainty_calibrator(artifacts_dir=artifacts_dir)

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
        run_local_date = date.fromisoformat(dates[0])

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

            if adaptive_models is not None and var.id in adaptive_models:
                weights, blended_points = blend_with_adaptive_artifact(
                    variable_id=var.id,
                    dates=dates,
                    latitude=latitude,
                    longitude=longitude,
                    run_local_date=run_local_date,
                    model_predictions=model_predictions,
                    learner=adaptive_models[var.id],
                )
            else:
                weights, blended_points = blend_variable(
                    dates=dates,
                    model_predictions=model_predictions,
                    priors=MODEL_PRIORS,
                )

            if calibrator is not None:
                blended_points = [
                    pt.model_copy(
                        update={
                            "uncertainty": calibrator.predict_interval(
                                method=blending_method,
                                variable_id=var.id,
                                lead_time_days=max(0, (date.fromisoformat(pt.date) - run_local_date).days),
                                predicted=pt.blended,
                                spread=pt.spread,
                            )
                        }
                    )
                    for pt in blended_points
                ]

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
            blending_method=blending_method,
            variables=variables,
        )
