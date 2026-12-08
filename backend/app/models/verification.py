from datetime import date
from typing import Literal

from pydantic import BaseModel

from app.forecasting.metrics import IMDSeason
from app.models.weather import VariableMetadata

ForecasterKind = Literal["model", "ensemble_baseline", "blended"]


class VerificationFilters(BaseModel):
    """Echoed query filters and observation provenance applied to verification."""

    variable: Literal["rain", "temp", "wind"]
    station_code: str | None = None
    macro_region: str | None = None
    season: IMDSeason | None = None
    lead_time_days: int | None = None
    start_date: date | None = None
    end_date: date | None = None
    provider: str | None = None
    observation_source: str


class ForecasterVerificationRow(BaseModel):
    """Deterministic verification metrics for a single model or ensemble/blended series."""

    forecaster_id: str
    forecaster_name: str
    kind: ForecasterKind
    sample_count: int
    rmse: float | None
    mae: float | None
    mbe: float | None
    correlation: float | None


class VerificationSummaryResponse(BaseModel):
    """Overall verification leaderboard across all 8 forecasters."""

    variable: VariableMetadata
    observation_source: str
    forecast_provider: str | None
    forecast_providers: list[str]
    matched_date_min: date | None
    matched_date_max: date | None
    sample_count: int
    filters: VerificationFilters
    forecasters: list[ForecasterVerificationRow]


class LeadTimeVerificationGroup(BaseModel):
    """Verification metrics stratified by forecast lead time in days."""

    lead_time_days: int
    sample_count: int
    matched_date_min: date | None
    matched_date_max: date | None
    forecast_providers: list[str]
    forecasters: list[ForecasterVerificationRow]


class VerificationByLeadTimeResponse(BaseModel):
    """Verification breakdown grouped by lead_time_days (0..6)."""

    variable: VariableMetadata
    observation_source: str
    forecast_provider: str | None
    forecast_providers: list[str]
    matched_date_min: date | None
    matched_date_max: date | None
    sample_count: int
    filters: VerificationFilters
    groups: list[LeadTimeVerificationGroup]


class RegionVerificationGroup(BaseModel):
    """Verification metrics stratified by benchmark station macro-region."""

    macro_region: str
    station_codes: list[str]
    sample_count: int
    matched_date_min: date | None
    matched_date_max: date | None
    forecast_providers: list[str]
    forecasters: list[ForecasterVerificationRow]


class VerificationByRegionResponse(BaseModel):
    """Verification breakdown grouped by India macro-region."""

    variable: VariableMetadata
    observation_source: str
    forecast_provider: str | None
    forecast_providers: list[str]
    matched_date_min: date | None
    matched_date_max: date | None
    sample_count: int
    filters: VerificationFilters
    groups: list[RegionVerificationGroup]


class SeasonVerificationGroup(BaseModel):
    """Verification metrics stratified by IMD meteorological season."""

    season: IMDSeason
    sample_count: int
    matched_date_min: date | None
    matched_date_max: date | None
    forecast_providers: list[str]
    forecasters: list[ForecasterVerificationRow]


class VerificationBySeasonResponse(BaseModel):
    """Verification breakdown grouped by IMD season."""

    variable: VariableMetadata
    observation_source: str
    forecast_provider: str | None
    forecast_providers: list[str]
    matched_date_min: date | None
    matched_date_max: date | None
    sample_count: int
    filters: VerificationFilters
    groups: list[SeasonVerificationGroup]
