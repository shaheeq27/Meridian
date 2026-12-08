from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Final
from zoneinfo import ZoneInfo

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
from app.services.http_client import (
    fetch_open_meteo_json,
    normalize_numeric_series,
    normalize_optional_float,
    normalize_optional_str,
)

_HOURLY_VAR_MAP: Final[tuple[tuple[str, str, str], ...]] = (
    ("rain", "precipitation", "sum"),
    ("temp", "temperature_2m", "max"),
    ("wind", "wind_speed_10m", "max"),
)
_REQUIRED_HOURS_PER_DAY: Final[int] = 24


@dataclass(frozen=True, slots=True)
class ReconstructedRun:
    """Reconstructed historical forecast run aligned to one local initialization date."""

    run_local_date: date
    forecast: ForecastResponse


def _extract_hourly_object(payload: dict[str, Any], service_name: str) -> tuple[dict[str, Any], list[date]]:
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict):
        raise MalformedUpstreamResponseError(f"{service_name} payload is missing 'hourly' object.")

    raw_times = hourly.get("time")
    if not isinstance(raw_times, list) or not raw_times or not all(
        isinstance(item, str) and len(item) >= 10 for item in raw_times
    ):
        raise MalformedUpstreamResponseError(
            f"{service_name} 'hourly.time' must be a non-empty list of ISO timestamp strings."
        )

    parsed_dates: list[date] = []
    for ts in raw_times:
        try:
            parsed_dates.append(date.fromisoformat(ts[:10]))
        except ValueError as exc:
            raise MalformedUpstreamResponseError(
                f"{service_name} returned invalid timestamp {ts!r} in 'hourly.time'."
            ) from exc

    return hourly, parsed_dates


def _aggregate_daily_from_hourly(
    hourly_dates: list[date],
    hourly_values: list[float | None],
    agg_mode: str,
) -> dict[date, float | None]:
    """Aggregate hourly values into local daily values strictly requiring 24 non-null hours."""
    grouped: dict[date, list[float | None]] = defaultdict(list)
    for local_date, value in zip(hourly_dates, hourly_values):
        grouped[local_date].append(value)

    daily_totals: dict[date, float | None] = {}
    for local_date, bucket in grouped.items():
        non_null = [v for v in bucket if v is not None]
        if len(non_null) != _REQUIRED_HOURS_PER_DAY or len(bucket) != _REQUIRED_HOURS_PER_DAY:
            daily_totals[local_date] = None
        elif agg_mode == "sum":
            daily_totals[local_date] = float(sum(non_null))
        else:
            daily_totals[local_date] = float(max(non_null))
    return daily_totals


def reconstruct_runs_from_daily_cells(
    *,
    latitude: float,
    longitude: float,
    elevation: float | None,
    timezone_name: str,
    daily_cells: dict[tuple[date, int, str, str], float | None],
) -> list[ReconstructedRun]:
    """Group `(valid_date, lead_day, var_id, model_id)` cells into daily-blended runs."""
    dates_by_run: dict[date, set[date]] = defaultdict(set)
    for valid_date, lead_day, _var_id, _model_id in daily_cells:
        run_local_date = valid_date - timedelta(days=lead_day)
        dates_by_run[run_local_date].add(valid_date)

    zone = ZoneInfo(timezone_name)
    reconstructed: list[ReconstructedRun] = []

    for run_local_date in sorted(dates_by_run.keys()):
        sorted_valid_dates = sorted(dates_by_run[run_local_date])
        date_strings = [d.isoformat() for d in sorted_valid_dates]

        # Anchor reconstructed capture timestamp at local midnight of run_local_date converted to UTC.
        retrieved_at_utc = datetime.combine(run_local_date, time(0, 0), tzinfo=zone).astimezone(
            timezone.utc
        )

        variables: dict[str, VariableForecast] = {}
        for var in WEATHER_VARIABLES:
            model_predictions: dict[str, list[float | None]] = {}
            for model in FORECAST_MODELS:
                series: list[float | None] = []
                for valid_d in sorted_valid_dates:
                    lead_day = (valid_d - run_local_date).days
                    series.append(daily_cells.get((valid_d, lead_day, var.id, model.id)))
                model_predictions[model.id] = series

            weights, blended_points = blend_variable(
                dates=date_strings,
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

        forecast = ForecastResponse(
            latitude=latitude,
            longitude=longitude,
            elevation=elevation,
            timezone=timezone_name,
            retrieved_at=retrieved_at_utc,
            forecast_days=len(sorted_valid_dates),
            dates=date_strings,
            blending_method=BLENDING_METHOD,
            variables=variables,
        )
        reconstructed.append(ReconstructedRun(run_local_date=run_local_date, forecast=forecast))

    return reconstructed


class PreviousRunsService:
    """Service for retrieving historical model runs from Open-Meteo Previous Model Runs API."""

    _SERVICE_NAME = "Open-Meteo Previous Runs"

    def __init__(self, client: httpx.AsyncClient, settings: Settings) -> None:
        self._client = client
        self._settings = settings

    async def fetch_hourly_aggregated_cells(
        self,
        *,
        latitude: float,
        longitude: float,
        start_date: date,
        end_date: date,
        timezone_name: str = "Asia/Kolkata",
        max_lead: int = 6,
    ) -> tuple[float | None, str, dict[tuple[date, int, str, str], float | None]]:
        """Fetch hourly previous-day model runs and aggregate into strict 24-hour daily values."""
        if start_date > end_date:
            raise ValueError("start_date must not be after end_date.")
        if not (0 <= max_lead <= 6):
            raise ValueError("max_lead must be between 0 and 6.")

        suffixes = ["" if lead == 0 else f"_previous_day{lead}" for lead in range(max_lead + 1)]
        hourly_params = [f"{hourly_var}{suffix}" for _var_id, hourly_var, _agg in _HOURLY_VAR_MAP for suffix in suffixes]

        payload = await fetch_open_meteo_json(
            client=self._client,
            url=self._settings.open_meteo_previous_runs_url,
            params={
                "latitude": latitude,
                "longitude": longitude,
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "hourly": ",".join(hourly_params),
                "models": ",".join(model.id for model in FORECAST_MODELS),
                "timezone": timezone_name,
            },
            timeout_seconds=self._settings.http_timeout_seconds,
            service_name=self._SERVICE_NAME,
        )

        hourly, hourly_dates = _extract_hourly_object(payload, self._SERVICE_NAME)
        elevation = normalize_optional_float(payload.get("elevation"), "elevation", self._SERVICE_NAME)
        resolved_tz = normalize_optional_str(payload.get("timezone"), "timezone", self._SERVICE_NAME) or timezone_name

        daily_cells: dict[tuple[date, int, str, str], float | None] = {}
        for var_id, hourly_var, agg_mode in _HOURLY_VAR_MAP:
            for lead_day in range(max_lead + 1):
                suffix = "" if lead_day == 0 else f"_previous_day{lead_day}"
                for model in FORECAST_MODELS:
                    key = f"{hourly_var}{suffix}_{model.id}"
                    series = normalize_numeric_series(
                        raw_series=hourly.get(key),
                        expected_length=len(hourly_dates),
                        series_key=key,
                    )
                    daily_map = _aggregate_daily_from_hourly(hourly_dates, series, agg_mode)
                    for valid_date, value in daily_map.items():
                        daily_cells[(valid_date, lead_day, var_id, model.id)] = value

        return elevation, resolved_tz, daily_cells

    async def fetch_reconstructed_runs(
        self,
        *,
        latitude: float,
        longitude: float,
        start_date: date,
        end_date: date,
        timezone_name: str = "Asia/Kolkata",
        max_lead: int = 6,
    ) -> list[ReconstructedRun]:
        """Convenience wrapper fetching one window and reconstructing runs directly."""
        elevation, resolved_tz, daily_cells = await self.fetch_hourly_aggregated_cells(
            latitude=latitude,
            longitude=longitude,
            start_date=start_date,
            end_date=end_date,
            timezone_name=timezone_name,
            max_lead=max_lead,
        )
        return reconstruct_runs_from_daily_cells(
            latitude=latitude,
            longitude=longitude,
            elevation=elevation,
            timezone_name=resolved_tz,
            daily_cells=daily_cells,
        )
