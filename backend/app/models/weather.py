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

TerrainRegime = Literal["plains", "coastal", "hilly"]
AdvisoryLevel = Literal["Watch", "Orange", "Red"]
DisagreementLevel = Literal["low", "moderate", "high"]


class WeatherAdvisory(BaseModel):
    """Single-point model-derived meteorological advisory evaluated against IMD criteria."""

    date: str
    variable_id: Literal["rain", "temp", "wind"]
    level: AdvisoryLevel
    category: str
    terrain_regime: TerrainRegime
    forecast_value: float
    unit: str
    threshold_value: float
    baseline_value: float | None = None
    departure: float | None = None
    trigger_basis: str
    models_exceeding: int | None = None
    total_available_models: int | None = None
    summary: str
    methodology_note: str


class DailyDisagreementPoint(BaseModel):
    """Per-day multi-model disagreement, AI-vs-NWP divergence, and outlier diagnostics."""

    date: str
    available_models: int
    spread: float | None
    ai_nwp_divergence: float | None
    outlier_models: list[str]
    disagreement_level: DisagreementLevel | None


class VariableDisagreementSummary(BaseModel):
    """Horizon-wide disagreement summary and outlier breakdown for one forecast variable."""

    variable_id: str
    peak_disagreement_date: str | None
    peak_spread: float | None
    mean_spread: float | None
    overall_level: DisagreementLevel | None
    most_frequent_outliers: list[str]
    outlier_counts: dict[str, int]
    mean_ai_nwp_divergence: float | None
    daily: list[DailyDisagreementPoint]


class ClimatologyAnomalySummary(BaseModel):
    """Comparison of blended forecast against nearest benchmark 2026 ERA5 seasonal baseline."""

    variable_id: str
    station_code: str
    station_name: str
    station_distance_km: float
    season: str
    source: str
    sample_count: int
    mean: float
    std: float
    p90: float
    forecast_mean: float | None
    forecast_peak: float | None
    anomaly_vs_mean: float | None
    peak_anomaly_vs_mean: float | None
    z_score: float | None
    exceeds_p90_days: int
    reference_note: str


class VariableExplanation(BaseModel):
    """Structured factual breakdown of weighting concentration, bias offset, uncertainty, and skill."""

    variable_id: str
    blending_method: ForecastBlendingMethod
    top_model_id: str | None
    top_model_name: str | None
    top_model_weight: float
    weight_concentration_hhi: float
    bias_correction_applied: float | None = None
    mean_uncertainty_width_80: float | None = None
    headline: str


class ForecastIntelligence(BaseModel):
    """Deterministic post-blend intelligence, IMD-aligned advisories, and uncertainty/baseline context."""

    terrain_regime: TerrainRegime
    nearest_macro_region: str | None = None
    advisories: list[WeatherAdvisory]
    disagreement: dict[str, VariableDisagreementSummary]
    anomalies: dict[str, ClimatologyAnomalySummary] | None = None
    explanations: dict[str, VariableExplanation]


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
    intelligence: ForecastIntelligence | None = None
