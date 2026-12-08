from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.cache import TTLCache
from app.core.config import (
    BLENDING_METHOD,
    FORECAST_MODELS,
    MODEL_PRIORS,
    WEATHER_VARIABLES,
    Settings,
)
from app.data.observation_repository import fetch_optional_seasonal_baseline
from app.forecasting.adaptive_weighting import (
    AdaptiveSimplexWeighter,
    blend_with_adaptive_artifact,
    load_adaptive_model,
)
from app.forecasting.blending import blend_variable
from app.forecasting.intelligence import analyze_forecast_intelligence
from app.forecasting.ml_dataset import resolve_nearest_macro_region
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

    def __init__(
        self,
        client: httpx.AsyncClient,
        settings: Settings,
        cache: TTLCache[tuple[Any, ...], ForecastResponse] | None = None,
    ) -> None:
        self._client = client
        self._settings = settings
        self._cache = cache

    async def get_forecast(
        self,
        latitude: float,
        longitude: float,
        forecast_days: int = 7,
        blending_method: ForecastBlendingMethod = BLENDING_METHOD,
        *,
        include_intelligence: bool = True,
        db_session: AsyncSession | None = None,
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

        cache = self._cache if self._settings.forecast_cache_ttl_seconds > 0 else None
        cache_key = (
            round(latitude, 3),
            round(longitude, 3),
            forecast_days,
            blending_method,
            include_intelligence,
        )
        if cache is not None:
            cached = cache.get(cache_key)
            if cached is not None:
                has_non_null = any(
                    pt.blended is not None
                    for var_fc in cached.variables.values()
                    for pt in var_fc.blended
                )
                has_unc = any(
                    pt.uncertainty is not None
                    for var_fc in cached.variables.values()
                    for pt in var_fc.blended
                )
                calibrator_matches = (calibrator is None and not has_unc) or (
                    calibrator is not None and (has_unc or not has_non_null)
                )
                if calibrator_matches:
                    return cached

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
        macro_region = resolve_nearest_macro_region(latitude, longitude)

        variables: dict[str, VariableForecast] = {}
        bias_offsets: dict[str, float | None] = {}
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
                learner = adaptive_models[var.id]
                weights, blended_points = blend_with_adaptive_artifact(
                    variable_id=var.id,
                    dates=dates,
                    latitude=latitude,
                    longitude=longitude,
                    run_local_date=run_local_date,
                    model_predictions=model_predictions,
                    learner=learner,
                )
                if isinstance(learner, AdaptiveSimplexWeighter):
                    applied_biases = [
                        learner.resolve_params(
                            macro_region,
                            max(0, (date.fromisoformat(pt.date) - run_local_date).days),
                        ).bias
                        for pt in blended_points
                        if pt.blended is not None
                    ]
                    bias_offsets[var.id] = (
                        sum(applied_biases) / len(applied_biases) if applied_biases else None
                    )
                else:
                    bias_offsets[var.id] = None
            else:
                weights, blended_points = blend_variable(
                    dates=dates,
                    model_predictions=model_predictions,
                    priors=MODEL_PRIORS,
                )
                bias_offsets[var.id] = None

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

        intelligence = None
        if include_intelligence:
            seasonal_baselines = await fetch_optional_seasonal_baseline(
                db_session,
                latitude=latitude,
                longitude=longitude,
                target_date=run_local_date,
                observation_source=self._settings.default_observation_source,
            )
            intelligence = analyze_forecast_intelligence(
                latitude=latitude,
                longitude=longitude,
                elevation=elevation,
                dates=dates,
                variables=variables,
                blending_method=blending_method,
                seasonal_baselines=seasonal_baselines,
                bias_offsets=bias_offsets,
            )

        response = ForecastResponse(
            latitude=latitude,
            longitude=longitude,
            elevation=elevation,
            timezone=tz_name,
            retrieved_at=datetime.now(timezone.utc),
            forecast_days=len(dates),
            dates=dates,
            blending_method=blending_method,
            variables=variables,
            intelligence=intelligence,
        )
        if cache is not None:
            cache.set(cache_key, response)
        return response
