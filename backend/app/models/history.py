from datetime import date, datetime

from pydantic import BaseModel

from app.models.weather import VariableMetadata


class LocationHistorySummary(BaseModel):
    """Benchmark location metadata paired with captured forecast run statistics."""

    id: int
    station_code: str | None
    name: str
    admin1: str | None
    country: str
    sub_region: str | None
    macro_region: str | None
    latitude: float
    longitude: float
    elevation: float | None
    timezone: str
    is_benchmark: bool
    is_active: bool
    total_runs: int
    latest_captured_at_utc: datetime | None


class HistoryLocationsResponse(BaseModel):
    """Response payload listing tracked benchmark locations."""

    count: int
    locations: list[LocationHistorySummary]


class ForecastRunSummary(BaseModel):
    """Compact summary for an archived forecast run."""

    id: int
    batch_id: str
    station_code: str | None
    location_name: str
    macro_region: str | None
    provider: str
    blending_method: str
    captured_at_utc: datetime
    run_local_date: date
    timezone: str
    forecast_days: int
    status: str
    error_message: str | None


class ForecastRunsPageResponse(BaseModel):
    """Paginated list of captured forecast runs."""

    total: int
    limit: int
    offset: int
    runs: list[ForecastRunSummary]


class RunLocationInfo(BaseModel):
    """Location snapshot metadata returned on run detail retrieval."""

    id: int
    station_code: str | None
    name: str
    admin1: str | None
    country: str
    sub_region: str | None
    macro_region: str | None
    latitude: float
    longitude: float
    timezone: str


class HistoricalBlendedPoint(BaseModel):
    """Single day of archived blended output with exact forecast lead time."""

    date: date
    lead_time_days: int
    blended: float | None
    lower: float | None
    upper: float | None
    spread: float | None
    available_models: int


class HistoricalVariableForecast(BaseModel):
    """Reconstructed variable forecast from an archived snapshot."""

    variable: VariableMetadata
    prior_weights: dict[str, float]
    weights: dict[str, float]
    models: dict[str, list[float | None]]
    blended: list[HistoricalBlendedPoint]


class ForecastRunDetailResponse(BaseModel):
    """Full reconstructed historical forecast snapshot for a single run."""

    id: int
    batch_id: str
    location: RunLocationInfo
    provider: str
    blending_method: str
    captured_at_utc: datetime
    run_local_date: date
    timezone: str
    forecast_days: int
    status: str
    error_message: str | None
    dates: list[date]
    lead_times_days: list[int]
    variables: dict[str, HistoricalVariableForecast]
