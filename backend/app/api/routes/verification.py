from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.data.database import execute_db_query, get_db_session
from app.data.repository import ForecastHistoryRepository
from app.data.verification_repository import VerificationRepository
from app.forecasting.metrics import IMDSeason
from app.forecasting.train_adaptive_models import load_benchmark_report
from app.forecasting.uncertainty import load_uncertainty_report
from app.models.verification import (
    MLBenchmarkResponse,
    UncertaintyCalibrationResponse,
    VerificationByLeadTimeResponse,
    VerificationByRegionResponse,
    VerificationBySeasonResponse,
    VerificationFilters,
    VerificationSummaryResponse,
)

router = APIRouter(prefix="/api/v1/verification", tags=["verification"])


async def _resolve_verification_filters(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    variable: Literal["rain", "temp", "wind"] = Query("temp"),
    station_code: str | None = Query(None, min_length=2, max_length=16),
    macro_region: str | None = Query(None, min_length=1, max_length=64),
    season: IMDSeason | None = Query(None),
    lead_time_days: int | None = Query(None, ge=0, le=6),
    start_date: date | None = Query(None),
    end_date: date | None = Query(None),
    provider: str | None = Query(None, min_length=1, max_length=64),
    observation_source: str | None = Query(None, min_length=1, max_length=64),
) -> VerificationFilters:
    """Validate verification query parameters and resolve benchmark station if filtered."""
    if start_date is not None and end_date is not None and start_date > end_date:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="start_date must not be after end_date.",
        )

    resolved_station_code: str | None = None
    if station_code is not None:
        history_repo = ForecastHistoryRepository(session)
        location = await execute_db_query(history_repo.get_location_by_station_code(station_code))
        if location is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Benchmark station {station_code!r} not found.",
            )
        resolved_station_code = location.station_code

    resolved_obs_source = observation_source or get_settings().default_observation_source
    return VerificationFilters(
        variable=variable,
        station_code=resolved_station_code,
        macro_region=macro_region,
        season=season,
        lead_time_days=lead_time_days,
        start_date=start_date,
        end_date=end_date,
        provider=provider,
        observation_source=resolved_obs_source,
    )


@router.get("/summary", response_model=VerificationSummaryResponse)
async def get_verification_summary(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    filters: Annotated[VerificationFilters, Depends(_resolve_verification_filters)],
) -> VerificationSummaryResponse:
    """Return overall RMSE, MAE, MBE, and Pearson correlation across all 8 forecasters."""
    repo = VerificationRepository(session)
    return await execute_db_query(repo.get_summary(filters))


@router.get("/by-lead-time", response_model=VerificationByLeadTimeResponse)
async def get_verification_by_lead_time(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    filters: Annotated[VerificationFilters, Depends(_resolve_verification_filters)],
) -> VerificationByLeadTimeResponse:
    """Return verification metrics grouped by forecast lead time (Day 0 to Day 6)."""
    repo = VerificationRepository(session)
    return await execute_db_query(repo.get_by_lead_time(filters))


@router.get("/by-region", response_model=VerificationByRegionResponse)
async def get_verification_by_region(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    filters: Annotated[VerificationFilters, Depends(_resolve_verification_filters)],
) -> VerificationByRegionResponse:
    """Return verification metrics grouped by benchmark macro-region."""
    repo = VerificationRepository(session)
    return await execute_db_query(repo.get_by_region(filters))


@router.get("/by-season", response_model=VerificationBySeasonResponse)
async def get_verification_by_season(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    filters: Annotated[VerificationFilters, Depends(_resolve_verification_filters)],
) -> VerificationBySeasonResponse:
    """Return verification metrics grouped by IMD meteorological season."""
    repo = VerificationRepository(session)
    return await execute_db_query(repo.get_by_season(filters))


def _load_report_or_503(loader, settings: Settings, detail: str):
    artifacts_dir = Path(settings.adaptive_artifacts_dir) if settings.adaptive_artifacts_dir else None
    try:
        return loader(artifacts_dir=artifacts_dir)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        ) from exc


@router.get("/ml-benchmark", response_model=MLBenchmarkResponse)
async def get_ml_benchmark(
    settings: Annotated[Settings, Depends(get_settings)],
) -> MLBenchmarkResponse:
    """Return walk-forward out-of-sample ML benchmark metrics and learned simplex weights."""
    return _load_report_or_503(
        load_benchmark_report,
        settings,
        "Adaptive ML benchmark report is not available yet.",
    )


@router.get("/uncertainty-calibration", response_model=UncertaintyCalibrationResponse)
async def get_uncertainty_calibration(
    settings: Annotated[Settings, Depends(get_settings)],
) -> UncertaintyCalibrationResponse:
    """Return M12 out-of-sample conformal uncertainty calibration metrics."""
    return _load_report_or_503(
        load_uncertainty_report,
        settings,
        "Calibrated uncertainty report is not available yet.",
    )
