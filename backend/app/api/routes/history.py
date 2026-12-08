from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import FORECAST_MODELS, WEATHER_VARIABLES
from app.data.database import execute_db_query, get_db_session
from app.data.repository import ForecastHistoryRepository
from app.models.history import (
    ForecastRunDetailResponse,
    ForecastRunsPageResponse,
    ForecastRunSummary,
    HistoricalBlendedPoint,
    HistoricalVariableForecast,
    HistoryLocationsResponse,
    LocationHistorySummary,
    RunLocationInfo,
)
from app.models.weather import VariableMetadata

router = APIRouter(prefix="/api/v1/history", tags=["history"])

_VARIABLE_META_BY_ID = {
    var.id: VariableMetadata(id=var.id, api_key=var.api_key, label=var.label, unit=var.unit)
    for var in WEATHER_VARIABLES
}
_MODEL_ORDER = {model.id: idx for idx, model in enumerate(FORECAST_MODELS)}


@router.get("/locations", response_model=HistoryLocationsResponse)
async def list_history_locations(
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> HistoryLocationsResponse:
    """List benchmark locations along with captured run counts and latest timestamp."""
    repo = ForecastHistoryRepository(session)
    rows = await execute_db_query(repo.list_locations_with_stats())
    locations = [
        LocationHistorySummary(
            id=loc.id,
            station_code=loc.station_code,
            name=loc.name,
            admin1=loc.admin1,
            country=loc.country,
            sub_region=loc.sub_region,
            macro_region=loc.macro_region,
            latitude=loc.latitude,
            longitude=loc.longitude,
            elevation=loc.elevation,
            timezone=loc.timezone,
            is_benchmark=loc.is_benchmark,
            is_active=loc.is_active,
            total_runs=total_runs,
            latest_captured_at_utc=latest_ts,
        )
        for loc, total_runs, latest_ts in rows
    ]
    return HistoryLocationsResponse(count=len(locations), locations=locations)


@router.get("/runs", response_model=ForecastRunsPageResponse)
async def list_history_runs(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    station_code: str | None = Query(None, min_length=2, max_length=16),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> ForecastRunsPageResponse:
    """List archived forecast runs newest first with optional station code filtering."""
    repo = ForecastHistoryRepository(session)
    rows, total = await execute_db_query(
        repo.list_runs(station_code=station_code, limit=limit, offset=offset)
    )
    runs = [
        ForecastRunSummary(
            id=run.id,
            batch_id=run.batch_id,
            station_code=loc.station_code,
            location_name=loc.name,
            macro_region=loc.macro_region,
            provider=run.provider,
            blending_method=run.blending_method,
            captured_at_utc=run.captured_at_utc,
            run_local_date=run.run_local_date,
            timezone=run.timezone,
            forecast_days=run.forecast_days,
            status=run.status,
            error_message=run.error_message,
        )
        for run, loc in rows
    ]
    return ForecastRunsPageResponse(total=total, limit=limit, offset=offset, runs=runs)


@router.get("/runs/{run_id}", response_model=ForecastRunDetailResponse)
async def get_history_run_detail(
    run_id: int,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> ForecastRunDetailResponse:
    """Reconstruct the complete archived forecast snapshot for a given run ID."""
    repo = ForecastHistoryRepository(session)
    detail = await execute_db_query(repo.get_run_detail(run_id))
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Forecast run {run_id} not found.",
        )

    run, loc, predictions, blended_rows, weight_rows = detail

    # Group child records by variable_id while preserving canonical variable & model order.
    preds_by_var_model: dict[str, dict[str, list[float | None]]] = {}
    for pred in predictions:
        preds_by_var_model.setdefault(pred.variable_id, {}).setdefault(pred.model_id, []).append(
            pred.predicted_value
        )

    blended_by_var: dict[str, list[HistoricalBlendedPoint]] = {}
    for b in blended_rows:
        blended_by_var.setdefault(b.variable_id, []).append(
            HistoricalBlendedPoint(
                date=b.valid_date,
                lead_time_days=b.lead_time_days,
                blended=b.blended_value,
                lower=b.lower_bound,
                upper=b.upper_bound,
                spread=b.spread,
                available_models=b.available_models,
            )
        )

    weights_by_var: dict[str, dict[str, float]] = {}
    priors_by_var: dict[str, dict[str, float]] = {}
    for w in weight_rows:
        weights_by_var.setdefault(w.variable_id, {})[w.model_id] = w.assigned_weight
        priors_by_var.setdefault(w.variable_id, {})[w.model_id] = w.prior_weight

    # Determine canonical valid dates and lead times from the first variable's blended series.
    ordered_var_ids = [
        var.id
        for var in WEATHER_VARIABLES
        if var.id in blended_by_var or var.id in preds_by_var_model
    ]
    for extra_var_id in blended_by_var:
        if extra_var_id not in ordered_var_ids:
            ordered_var_ids.append(extra_var_id)

    dates: list = []
    lead_times_days: list[int] = []
    if ordered_var_ids and ordered_var_ids[0] in blended_by_var:
        first_series = blended_by_var[ordered_var_ids[0]]
        dates = [pt.date for pt in first_series]
        lead_times_days = [pt.lead_time_days for pt in first_series]

    variables: dict[str, HistoricalVariableForecast] = {}
    for var_id in ordered_var_ids:
        var_meta = _VARIABLE_META_BY_ID.get(
            var_id,
            VariableMetadata(id=var_id, api_key=var_id, label=var_id, unit=""),
        )
        raw_models = preds_by_var_model.get(var_id, {})
        sorted_model_ids = sorted(
            raw_models.keys(),
            key=lambda mid: (_MODEL_ORDER.get(mid, len(_MODEL_ORDER)), mid),
        )
        ordered_models = {mid: raw_models[mid] for mid in sorted_model_ids}
        raw_weights = weights_by_var.get(var_id, {})
        raw_priors = priors_by_var.get(var_id, {})
        ordered_weights = {mid: raw_weights[mid] for mid in sorted_model_ids if mid in raw_weights}
        ordered_priors = {mid: raw_priors[mid] for mid in sorted_model_ids if mid in raw_priors}

        variables[var_id] = HistoricalVariableForecast(
            variable=var_meta,
            prior_weights=ordered_priors,
            weights=ordered_weights,
            models=ordered_models,
            blended=blended_by_var.get(var_id, []),
        )

    return ForecastRunDetailResponse(
        id=run.id,
        batch_id=run.batch_id,
        location=RunLocationInfo(
            id=loc.id,
            station_code=loc.station_code,
            name=loc.name,
            admin1=loc.admin1,
            country=loc.country,
            sub_region=loc.sub_region,
            macro_region=loc.macro_region,
            latitude=loc.latitude,
            longitude=loc.longitude,
            timezone=loc.timezone,
        ),
        provider=run.provider,
        blending_method=run.blending_method,
        captured_at_utc=run.captured_at_utc,
        run_local_date=run.run_local_date,
        timezone=run.timezone,
        forecast_days=run.forecast_days,
        status=run.status,
        error_message=run.error_message,
        dates=dates,
        lead_times_days=lead_times_days,
        variables=variables,
    )
