from datetime import date, datetime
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


class MLMethodMetricsRow(BaseModel):
    """Out-of-sample verification metrics for one baseline or adaptive ML method."""

    method: Literal[
        "equal_weight_ensemble",
        "consensus_mad_baseline",
        "adaptive_simplex_ml",
        "hist_gbr_ml",
    ]
    sample_count: int
    rmse: float | None
    mae: float | None
    mbe: float | None
    correlation: float | None


class MLStratifiedMetrics(BaseModel):
    """Out-of-sample method comparison for one stratum (season or lead time)."""

    key: str
    sample_count: int
    methods: list[MLMethodMetricsRow]


class MLFoldSummary(BaseModel):
    """Diagnostics for a single walk-forward validation fold with 7-day purge gap."""

    fold: int
    cutoff_date: date
    train_start_date: date
    train_end_date: date
    test_start_date: date
    test_end_date: date
    train_samples: int
    test_samples: int
    methods: list[MLMethodMetricsRow]


class SimplexWeightEntry(BaseModel):
    """Learned convex-combination weights and intercept for one scope or slice."""

    scope: Literal["global", "region_lead_bucket"]
    macro_region: str | None
    lead_bucket: str | None
    sample_count: int
    bias: float
    weights: dict[str, float]


class VariableMLBenchmark(BaseModel):
    """Full walk-forward out-of-sample benchmark and learned simplex weights per variable."""

    variable: VariableMetadata
    full_train_samples: int
    out_of_sample_samples: int
    overall: list[MLMethodMetricsRow]
    by_season: list[MLStratifiedMetrics]
    by_lead_time: list[MLStratifiedMetrics]
    folds: list[MLFoldSummary]
    learned_simplex_weights: list[SimplexWeightEntry]


class MLBenchmarkResponse(BaseModel):
    """Saved M11 walk-forward out-of-sample evaluation report and adaptive weights."""

    model_version: str
    trained_at_utc: datetime
    forecast_provider: str
    observation_source: str
    dataset_date_min: date
    dataset_date_max: date
    evaluation_date_min: date
    evaluation_date_max: date
    min_train_days: int
    purge_gap_days: int
    test_window_days: int
    fold_count: int
    variables: dict[str, VariableMLBenchmark]


class UncertaintySliceMetrics(BaseModel):
    """Out-of-sample empirical coverage and sharpness metrics for conformal intervals."""

    lead_bucket: str
    sample_count: int
    raw_spread_coverage: float | None
    coverage_80: float | None
    mean_width_80: float | None
    coverage_95: float | None
    mean_width_95: float | None
    pinball_loss_80: float | None


class UncertaintyVariantComparison(BaseModel):
    """Out-of-sample benchmark summary for one candidate conformal calibration variant."""

    variant: Literal["conformal_residual_quantiles", "conformal_spread_scaled"]
    overall: UncertaintySliceMetrics


class MethodUncertaintyCalibration(BaseModel):
    """Out-of-sample conformal calibration report for a single forecasting method."""

    method: Literal["consensus_mad_baseline", "adaptive_simplex_ml", "hist_gbr_ml"]
    selected_variant: Literal["conformal_residual_quantiles", "conformal_spread_scaled"]
    overall: UncertaintySliceMetrics
    by_lead_bucket: list[UncertaintySliceMetrics]
    variant_comparison: list[UncertaintyVariantComparison]


class VariableUncertaintyCalibration(BaseModel):
    """Per-variable calibrated uncertainty report across supported forecast methods."""

    variable: VariableMetadata
    methods: dict[str, MethodUncertaintyCalibration]


class UncertaintyCalibrationResponse(BaseModel):
    """Saved M12 out-of-sample uncertainty calibration benchmark report."""

    model_version: str
    calibrated_at_utc: datetime
    forecast_provider: str
    observation_source: str
    evaluation_date_min: date
    evaluation_date_max: date
    purge_gap_days: int
    variables: dict[str, VariableUncertaintyCalibration]
