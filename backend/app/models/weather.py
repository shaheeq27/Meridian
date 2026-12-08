from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class LocationResult(BaseModel):
    """A single geocoded location candidate."""

    name: str
    latitude: float
    longitude: float
    admin1: str | None = None
    country: str | None = None
    country_code: str | None = None
    timezone: str | None = None


class GeocodeResponse(BaseModel):
    """Response payload for location search queries."""

    query: str
    count: int
    results: list[LocationResult]


class ModelMetadata(BaseModel):
    """Public metadata for a supported forecast model."""

    id: str
    name: str
    category: str
    prior_weight: float


class VariableMetadata(BaseModel):
    """Public metadata for a supported forecast variable."""

    id: str
    api_key: str
    label: str
    unit: str


class ModelsCatalogResponse(BaseModel):
    """Catalog of supported weather models, variables, and baseline blending metadata."""

    provider: str
    default_forecast_days: int
    blending_method: str
    models: list[ModelMetadata]
    variables: list[VariableMetadata]


class UncertaintyInterval(BaseModel):
    """Calibrated conformal prediction intervals for a daily forecast point."""

    method: str
    p10: float
    p90: float
    p025: float
    p975: float
    width_80: float
    width_95: float


class DailyBlendedPoint(BaseModel):
    """Single day of consensus-blended forecast output and inter-model spread."""

    date: str
    blended: float | None
    lower: float | None
    upper: float | None
    spread: float | None
    available_models: int
    uncertainty: UncertaintyInterval | None = None


class VariableForecast(BaseModel):
    """Per-model predictions, baseline consensus weights, and blended daily series."""

    variable: VariableMetadata
    weights: dict[str, float]
    models: dict[str, list[float | None]]
    blended: list[DailyBlendedPoint]


ForecastBlendingMethod = Literal[
    "consensus_mad_baseline",
    "adaptive_simplex_ml",
    "hist_gbr_ml",
]


class ForecastResponse(BaseModel):
    """Multi-model forecast and consensus baseline output for a coordinate pair."""

    latitude: float
    longitude: float
    elevation: float | None
    timezone: str | None
    retrieved_at: datetime
    forecast_days: int
    dates: list[str]
    blending_method: ForecastBlendingMethod
    variables: dict[str, VariableForecast]
