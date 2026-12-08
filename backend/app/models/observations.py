from datetime import date, datetime

from pydantic import BaseModel


class ObservationRecord(BaseModel):
    """Normalized daily observed/reanalysis value for one variable and date."""

    valid_date: date
    variable_id: str
    observed_value: float | None


class DailyObservationBatch(BaseModel):
    """Normalized batch of daily observations retrieved from an upstream archive API."""

    latitude: float
    longitude: float
    elevation: float | None
    timezone: str | None
    source: str
    start_date: date
    end_date: date
    dates: list[date]
    records: list[ObservationRecord]


class ObservationCoverageSummary(BaseModel):
    """Per-station observation date coverage and completeness summary."""

    station_code: str | None
    name: str
    macro_region: str | None
    source: str
    min_date: date | None
    max_date: date | None
    total_rows: int
    non_null_rows: int


class ObservationCoverageResponse(BaseModel):
    """Coverage summary across benchmark locations for an observation source."""

    source: str
    count: int
    locations: list[ObservationCoverageSummary]


class ObservationItem(BaseModel):
    """Single stored daily observation entry returned by the read API."""

    valid_date: date
    variable_id: str
    unit: str
    source: str
    observed_value: float | None
    ingested_at_utc: datetime


class ObservationsListResponse(BaseModel):
    """Filtered daily observations for a benchmark station."""

    station_code: str | None
    location_name: str
    source: str
    start_date: date | None
    end_date: date | None
    variable: str | None
    count: int
    observations: list[ObservationItem]
