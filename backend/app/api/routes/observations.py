from datetime import date
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import WEATHER_VARIABLES
from app.data.database import execute_db_query, get_db_session
from app.data.observation_repository import ObservationRepository
from app.data.repository import ForecastHistoryRepository
from app.models.observations import (
    ObservationCoverageResponse,
    ObservationCoverageSummary,
    ObservationItem,
    ObservationsListResponse,
)

router = APIRouter(prefix="/api/v1/observations", tags=["observations"])

_UNITS_BY_VAR = {var.id: var.unit for var in WEATHER_VARIABLES}


@router.get("/coverage", response_model=ObservationCoverageResponse)
async def get_observation_coverage(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    source: str = Query("open_meteo_era5_reanalysis", min_length=1, max_length=64),
) -> ObservationCoverageResponse:
    """Return per-benchmark-city observation date bounds and row completeness."""
    repo = ObservationRepository(session)
    rows = await execute_db_query(repo.get_coverage_summary(source=source))
    locations = [
        ObservationCoverageSummary(
            station_code=loc.station_code,
            name=loc.name,
            macro_region=loc.macro_region,
            source=source,
            min_date=min_date,
            max_date=max_date,
            total_rows=total_rows,
            non_null_rows=non_null_rows,
        )
        for loc, min_date, max_date, total_rows, non_null_rows in rows
    ]
    return ObservationCoverageResponse(
        source=source,
        count=len(locations),
        locations=locations,
    )


@router.get("", response_model=ObservationsListResponse)
async def list_observations(
    session: Annotated[AsyncSession, Depends(get_db_session)],
    station_code: str = Query(..., min_length=2, max_length=16),
    start_date: date | None = Query(None),
    end_date: date | None = Query(None),
    variable: Literal["rain", "temp", "wind"] | None = Query(None),
    source: str = Query("open_meteo_era5_reanalysis", min_length=1, max_length=64),
) -> ObservationsListResponse:
    """Return stored daily observations for a station filtered by date range, variable, and source."""
    if start_date is not None and end_date is not None and start_date > end_date:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="start_date must not be after end_date.",
        )

    history_repo = ForecastHistoryRepository(session)
    location = await execute_db_query(history_repo.get_location_by_station_code(station_code))
    if location is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Benchmark station {station_code!r} not found.",
        )

    obs_repo = ObservationRepository(session)
    rows = await execute_db_query(
        obs_repo.get_observations(
            station_code=station_code,
            start_date=start_date,
            end_date=end_date,
            variable_id=variable,
            source=source,
        )
    )
    items = [
        ObservationItem(
            valid_date=row.valid_date,
            variable_id=row.variable_id,
            unit=_UNITS_BY_VAR.get(row.variable_id, ""),
            source=row.source,
            observed_value=row.observed_value,
            ingested_at_utc=row.ingested_at_utc,
        )
        for row in rows
    ]
    return ObservationsListResponse(
        station_code=location.station_code,
        location_name=location.name,
        source=source,
        start_date=start_date,
        end_date=end_date,
        variable=variable,
        count=len(items),
        observations=items,
    )
