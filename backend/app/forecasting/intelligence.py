from collections import Counter
from collections.abc import Mapping, Sequence
import math
from typing import Any, Final, Literal

from app.core.config import FORECAST_MODELS, WEATHER_VARIABLES
from app.data.observation_repository import SeasonalReferenceStats
from app.forecasting.blending import compute_median
from app.forecasting.ml_dataset import resolve_nearest_macro_region
from app.models.weather import (
    AdvisoryLevel,
    ClimatologyAnomalySummary,
    DailyBlendedPoint,
    DailyDisagreementPoint,
    DisagreementLevel,
    ForecastBlendingMethod,
    ForecastIntelligence,
    TerrainRegime,
    VariableDisagreementSummary,
    VariableExplanation,
    VariableForecast,
    WeatherAdvisory,
)

_COASTAL_MACRO_REGIONS: Final[frozenset[str]] = frozenset({"West coast", "East coast", "Peninsula"})
_MODEL_ORDER: Final[tuple[str, ...]] = tuple(spec.id for spec in FORECAST_MODELS)
_MODEL_NAMES: Final[dict[str, str]] = {spec.id: spec.name for spec in FORECAST_MODELS}
_VAR_META: Final[dict[str, tuple[str, str]]] = {
    spec.id: (spec.label, spec.unit) for spec in WEATHER_VARIABLES
}
_AIFS_MODEL_ID: Final[str] = "ecmwf_aifs025_single"
_MIN_MAD_SCALE: Final[float] = 0.5
_OUTLIER_Z_THRESHOLD: Final[float] = 2.0

_DISAGREEMENT_THRESHOLDS: Final[dict[str, tuple[float, float]]] = {
    "temp": (1.5, 3.0),
    "rain": (5.0, 20.0),
    "wind": (5.0, 12.0),
}

_METHOD_LABELS: Final[dict[ForecastBlendingMethod, str]] = {
    "consensus_mad_baseline": "Consensus MAD",
    "adaptive_simplex_ml": "Adaptive ML",
    "hist_gbr_ml": "Hist GBR",
}

_IMD_METHODOLOGY_NOTE: Final[str] = (
    "Single-point model-derived advisory (not an official IMD warning). Caveats: "
    "(1) daily rainfall covers 00:00-24:00 local time rather than IMD's 08:30-08:30 IST day; "
    "(2) wind speed reflects daily maximum hourly grid-cell 10m wind rather than 3-minute sustained MSW; "
    "(3) official IMD warnings require multi-station coverage and persistence (often >=2 days for heat waves)."
)

_ERA5_REFERENCE_NOTE: Final[str] = (
    "Computed from nearest stored 2026 Open-Meteo ERA5 seasonal reanalysis archive (<=100 km); "
    "represents a 2026 seasonal reference baseline rather than a 30-year IMD climatological normal."
)


def classify_terrain_regime(
    latitude: float,
    longitude: float,
    elevation: float | None,
    macro_region: str | None,
) -> TerrainRegime:
    """Classify a coordinate pair into IMD heat-wave terrain regimes (`plains`, `coastal`, `hilly`)."""
    del latitude, longitude  # Elevation and coastal macro-region determine terrain regime.
    if elevation is not None and elevation >= 1000.0:
        return "hilly"
    if macro_region in _COASTAL_MACRO_REGIONS and (elevation is None or elevation < 200.0):
        return "coastal"
    return "plains"


def _extract_temp_baseline_mean(climatology_baseline: Any) -> float | None:
    """Resolve optional seasonal max-temperature baseline mean from float, mapping, or stats object."""
    if climatology_baseline is None or isinstance(climatology_baseline, bool):
        return None
    if isinstance(climatology_baseline, (int, float)):
        val = float(climatology_baseline)
        return val if math.isfinite(val) else None
    if isinstance(climatology_baseline, Mapping):
        if "temp" in climatology_baseline:
            return _extract_temp_baseline_mean(climatology_baseline["temp"])
        if "mean" in climatology_baseline:
            return _extract_temp_baseline_mean(climatology_baseline["mean"])
        return None
    for attr in ("mean", "reference_mean"):
        if hasattr(climatology_baseline, attr):
            return _extract_temp_baseline_mean(getattr(climatology_baseline, attr))
    return None


def _evaluate_rain_day(
    date_str: str,
    day_idx: int,
    point: DailyBlendedPoint,
    rain_models: Mapping[str, Sequence[float | None]],
    terrain_regime: TerrainRegime,
) -> WeatherAdvisory | None:
    if point.blended is None:
        return None

    blended = float(point.blended)
    if blended >= 204.5:
        return WeatherAdvisory(
            date=date_str,
            variable_id="rain",
            level="Red",
            category="Extremely Heavy Rainfall",
            terrain_regime=terrain_regime,
            forecast_value=blended,
            unit="mm",
            threshold_value=204.5,
            trigger_basis="blended_forecast",
            summary=f"Blended 24h rainfall forecast of {blended:.1f} mm exceeds the 204.5 mm IMD red threshold.",
            methodology_note=_IMD_METHODOLOGY_NOTE,
        )
    if blended >= 115.6:
        return WeatherAdvisory(
            date=date_str,
            variable_id="rain",
            level="Red",
            category="Very Heavy Rainfall",
            terrain_regime=terrain_regime,
            forecast_value=blended,
            unit="mm",
            threshold_value=115.6,
            trigger_basis="blended_forecast",
            summary=f"Blended 24h rainfall forecast of {blended:.1f} mm reaches the 115.6 mm IMD very heavy threshold.",
            methodology_note=_IMD_METHODOLOGY_NOTE,
        )
    if blended >= 64.5:
        return WeatherAdvisory(
            date=date_str,
            variable_id="rain",
            level="Orange",
            category="Heavy Rainfall",
            terrain_regime=terrain_regime,
            forecast_value=blended,
            unit="mm",
            threshold_value=64.5,
            trigger_basis="blended_forecast",
            summary=f"Blended 24h rainfall forecast of {blended:.1f} mm reaches the 64.5 mm IMD heavy threshold.",
            methodology_note=_IMD_METHODOLOGY_NOTE,
        )

    spread_triggers = point.upper is not None and point.upper >= 64.5
    p90_triggers = point.uncertainty is not None and point.uncertainty.p90 >= 64.5
    if spread_triggers or p90_triggers:
        avail_vals = [
            float(series[day_idx])
            for series in rain_models.values()
            if day_idx < len(series) and series[day_idx] is not None
        ]
        exceed_count = sum(1 for v in avail_vals if v >= 64.5)
        total_avail = len(avail_vals) if avail_vals else point.available_models
        if spread_triggers:
            basis = "model_spread_watch"
            summary = (
                f"Blended rainfall is {blended:.1f} mm, while {exceed_count} of {total_avail} models "
                f"exceed 64.5 mm (upper spread {point.upper:.1f} mm)."
            )
        else:
            p90_val = point.uncertainty.p90 if point.uncertainty is not None else 64.5
            basis = "conformal_p90_watch"
            summary = (
                f"Blended rainfall is {blended:.1f} mm ({exceed_count} of {total_avail} models >= 64.5 mm), "
                f"with calibrated p90 reaching {p90_val:.1f} mm."
            )
        return WeatherAdvisory(
            date=date_str,
            variable_id="rain",
            level="Watch",
            category="Heavy Rainfall Risk",
            terrain_regime=terrain_regime,
            forecast_value=blended,
            unit="mm",
            threshold_value=64.5,
            trigger_basis=basis,
            models_exceeding=exceed_count,
            total_available_models=total_avail,
            summary=summary,
            methodology_note=_IMD_METHODOLOGY_NOTE,
        )
    return None


def _evaluate_temp_day(
    date_str: str,
    point: DailyBlendedPoint,
    terrain_regime: TerrainRegime,
    baseline_mean: float | None,
) -> WeatherAdvisory | None:
    if point.blended is None:
        return None

    blended = float(point.blended)
    base_threshold = 40.0 if terrain_regime == "plains" else (37.0 if terrain_regime == "coastal" else 30.0)
    departure = (blended - baseline_mean) if baseline_mean is not None else None

    if terrain_regime == "plains" and blended >= 47.0:
        return WeatherAdvisory(
            date=date_str,
            variable_id="temp",
            level="Red",
            category="Severe Heat Wave (Absolute)",
            terrain_regime=terrain_regime,
            forecast_value=blended,
            unit="°C",
            threshold_value=47.0,
            baseline_value=baseline_mean,
            departure=departure,
            trigger_basis="blended_forecast",
            summary=f"Blended Tmax of {blended:.1f} °C reaches the 47.0 °C plains absolute severe heat-wave threshold.",
            methodology_note=_IMD_METHODOLOGY_NOTE,
        )

    if departure is not None and blended >= base_threshold and departure > 6.4:
        return WeatherAdvisory(
            date=date_str,
            variable_id="temp",
            level="Red",
            category="Severe Heat Wave (Departure)",
            terrain_regime=terrain_regime,
            forecast_value=blended,
            unit="°C",
            threshold_value=base_threshold,
            baseline_value=baseline_mean,
            departure=departure,
            trigger_basis="heat_departure",
            summary=(
                f"Blended Tmax of {blended:.1f} °C exceeds {base_threshold:.0f} °C ({terrain_regime}) "
                f"with +{departure:.1f} °C departure (>6.4 °C) above {baseline_mean:.1f} °C baseline."
            ),
            methodology_note=_IMD_METHODOLOGY_NOTE,
        )

    if terrain_regime == "plains" and blended >= 45.0:
        return WeatherAdvisory(
            date=date_str,
            variable_id="temp",
            level="Orange",
            category="Heat Wave (Absolute)",
            terrain_regime=terrain_regime,
            forecast_value=blended,
            unit="°C",
            threshold_value=45.0,
            baseline_value=baseline_mean,
            departure=departure,
            trigger_basis="blended_forecast",
            summary=f"Blended Tmax of {blended:.1f} °C reaches the 45.0 °C plains absolute heat-wave threshold.",
            methodology_note=_IMD_METHODOLOGY_NOTE,
        )

    if departure is not None and blended >= base_threshold and departure >= 4.5:
        category = (
            "Heat Wave (Coastal Departure)"
            if terrain_regime == "coastal"
            else "Heat Wave (Departure)"
        )
        return WeatherAdvisory(
            date=date_str,
            variable_id="temp",
            level="Orange",
            category=category,
            terrain_regime=terrain_regime,
            forecast_value=blended,
            unit="°C",
            threshold_value=base_threshold,
            baseline_value=baseline_mean,
            departure=departure,
            trigger_basis="heat_departure",
            summary=(
                f"Blended Tmax of {blended:.1f} °C exceeds {base_threshold:.0f} °C ({terrain_regime}) "
                f"with +{departure:.1f} °C departure (>=4.5 °C) above {baseline_mean:.1f} °C baseline."
            ),
            methodology_note=_IMD_METHODOLOGY_NOTE,
        )

    if baseline_mean is None and (
        (terrain_regime == "plains" and 40.0 <= blended < 45.0)
        or (terrain_regime == "coastal" and blended >= 37.0)
    ):
        return WeatherAdvisory(
            date=date_str,
            variable_id="temp",
            level="Watch",
            category="Elevated Heat Threshold",
            terrain_regime=terrain_regime,
            forecast_value=blended,
            unit="°C",
            threshold_value=base_threshold,
            trigger_basis="elevated_threshold_watch",
            summary=(
                f"Blended Tmax of {blended:.1f} °C reaches the {base_threshold:.0f} °C {terrain_regime} watch "
                f"threshold without a local seasonal departure baseline."
            ),
            methodology_note=_IMD_METHODOLOGY_NOTE,
        )

    return None


def _evaluate_wind_day(
    date_str: str,
    point: DailyBlendedPoint,
    terrain_regime: TerrainRegime,
) -> WeatherAdvisory | None:
    if point.blended is None:
        return None

    blended = float(point.blended)
    tiers: tuple[tuple[float, AdvisoryLevel, str], ...] = (
        (89.0, "Red", "Severe Gale / Cyclonic Wind"),
        (62.0, "Orange", "Gale-Force Wind"),
        (50.0, "Watch", "Strong / Squally Wind"),
    )
    for threshold, level, category in tiers:
        if blended >= threshold:
            return WeatherAdvisory(
                date=date_str,
                variable_id="wind",
                level=level,
                category=category,
                terrain_regime=terrain_regime,
                forecast_value=blended,
                unit="km/h",
                threshold_value=threshold,
                trigger_basis="blended_forecast",
                summary=f"Blended max 10m wind of {blended:.1f} km/h reaches the {threshold:.0f} km/h {category.lower()} threshold.",
                methodology_note=_IMD_METHODOLOGY_NOTE,
            )
    return None


def evaluate_imd_advisories(
    dates: Sequence[str],
    variables: Mapping[str, VariableForecast],
    terrain_regime: TerrainRegime,
    climatology_baseline: Any = None,
) -> list[WeatherAdvisory]:
    """Evaluate single-point daily blended forecasts against terrain-aware IMD advisory criteria."""
    baseline_mean = _extract_temp_baseline_mean(climatology_baseline)
    advisories: list[WeatherAdvisory] = []

    rain_var = variables.get("rain")
    temp_var = variables.get("temp")
    wind_var = variables.get("wind")

    for day_idx, date_str in enumerate(dates):
        if rain_var is not None and day_idx < len(rain_var.blended):
            adv = _evaluate_rain_day(date_str, day_idx, rain_var.blended[day_idx], rain_var.models, terrain_regime)
            if adv is not None:
                advisories.append(adv)
        if temp_var is not None and day_idx < len(temp_var.blended):
            adv = _evaluate_temp_day(date_str, temp_var.blended[day_idx], terrain_regime, baseline_mean)
            if adv is not None:
                advisories.append(adv)
        if wind_var is not None and day_idx < len(wind_var.blended):
            adv = _evaluate_wind_day(date_str, wind_var.blended[day_idx], terrain_regime)
            if adv is not None:
                advisories.append(adv)

    return advisories


def _classify_spread_level(variable_id: str, spread: float | None) -> DisagreementLevel | None:
    if spread is None:
        return None
    low_cut, mod_cut = _DISAGREEMENT_THRESHOLDS.get(variable_id, (5.0, 12.0))
    if spread < low_cut:
        return "low"
    if spread < mod_cut:
        return "moderate"
    return "high"


def analyze_model_disagreement(
    dates: Sequence[str],
    variable_forecast: VariableForecast,
    variable_id: str,
) -> VariableDisagreementSummary:
    """Compute per-day spread, AI-vs-NWP divergence, and normalized MAD outliers across models."""
    ordered_model_ids = [m for m in _MODEL_ORDER if m in variable_forecast.models]
    for model_id in variable_forecast.models:
        if model_id not in ordered_model_ids:
            ordered_model_ids.append(model_id)

    daily_points: list[DailyDisagreementPoint] = []
    outlier_counter: Counter[str] = Counter()
    valid_spreads: list[tuple[str, float]] = []
    ai_nwp_diffs: list[float] = []

    for day_idx, date_str in enumerate(dates):
        available: list[tuple[str, float]] = [
            (model_id, float(variable_forecast.models[model_id][day_idx]))  # type: ignore[arg-type]
            for model_id in ordered_model_ids
            if day_idx < len(variable_forecast.models[model_id])
            and variable_forecast.models[model_id][day_idx] is not None
        ]

        if not available:
            daily_points.append(
                DailyDisagreementPoint(
                    date=date_str,
                    available_models=0,
                    spread=None,
                    ai_nwp_divergence=None,
                    outlier_models=[],
                    disagreement_level=None,
                )
            )
            continue

        vals = [val for _, val in available]
        spread = max(vals) - min(vals)
        valid_spreads.append((date_str, spread))

        by_model = dict(available)
        aifs_val = by_model.get(_AIFS_MODEL_ID)
        physics_vals = [val for model_id, val in available if model_id != _AIFS_MODEL_ID]
        ai_nwp_div = (
            aifs_val - (sum(physics_vals) / len(physics_vals))
            if (aifs_val is not None and physics_vals)
            else None
        )
        if ai_nwp_div is not None:
            ai_nwp_diffs.append(ai_nwp_div)

        outliers: list[str] = []
        if len(available) >= 3:
            med = compute_median(vals)
            mad = compute_median([abs(v - med) for v in vals])
            scale = max(mad, _MIN_MAD_SCALE)
            for model_id, val in available:
                if abs(val - med) / scale >= _OUTLIER_Z_THRESHOLD:
                    outliers.append(model_id)
                    outlier_counter[model_id] += 1

        daily_points.append(
            DailyDisagreementPoint(
                date=date_str,
                available_models=len(available),
                spread=spread,
                ai_nwp_divergence=ai_nwp_div,
                outlier_models=outliers,
                disagreement_level=_classify_spread_level(variable_id, spread),
            )
        )

    peak_date: str | None = None
    peak_spread: float | None = None
    mean_spread: float | None = None
    if valid_spreads:
        peak_date, peak_spread = max(valid_spreads, key=lambda pair: pair[1])
        mean_spread = sum(sp for _, sp in valid_spreads) / len(valid_spreads)

    model_rank = {model_id: idx for idx, model_id in enumerate(ordered_model_ids)}
    ranked_outliers = sorted(
        outlier_counter.items(),
        key=lambda item: (-item[1], model_rank.get(item[0], len(ordered_model_ids))),
    )

    return VariableDisagreementSummary(
        variable_id=variable_id,
        peak_disagreement_date=peak_date,
        peak_spread=peak_spread,
        mean_spread=mean_spread,
        overall_level=_classify_spread_level(variable_id, mean_spread),
        most_frequent_outliers=[model_id for model_id, _ in ranked_outliers],
        outlier_counts=dict(ranked_outliers),
        mean_ai_nwp_divergence=(
            sum(ai_nwp_diffs) / len(ai_nwp_diffs) if ai_nwp_diffs else None
        ),
        daily=daily_points,
    )


def build_climatology_anomaly(
    variable_id: str,
    variable_forecast: VariableForecast,
    baseline: SeasonalReferenceStats,
) -> ClimatologyAnomalySummary:
    """Compare blended forecast series against nearest stored 2026 ERA5 seasonal baseline stats."""
    blended_vals = [float(pt.blended) for pt in variable_forecast.blended if pt.blended is not None]
    forecast_mean = (sum(blended_vals) / len(blended_vals)) if blended_vals else None
    forecast_peak = max(blended_vals) if blended_vals else None
    anomaly_vs_mean = (forecast_mean - baseline.mean) if forecast_mean is not None else None
    peak_anomaly_vs_mean = (forecast_peak - baseline.mean) if forecast_peak is not None else None
    z_score = (
        (forecast_mean - baseline.mean) / baseline.std
        if (forecast_mean is not None and baseline.std > 1e-6)
        else None
    )
    exceeds_p90_days = sum(1 for v in blended_vals if v > baseline.p90)

    return ClimatologyAnomalySummary(
        variable_id=variable_id,
        station_code=baseline.station_code,
        station_name=baseline.station_name,
        station_distance_km=baseline.distance_km,
        season=baseline.season,
        source=baseline.source,
        sample_count=baseline.sample_count,
        mean=baseline.mean,
        std=baseline.std,
        p90=baseline.p90,
        forecast_mean=forecast_mean,
        forecast_peak=forecast_peak,
        anomaly_vs_mean=anomaly_vs_mean,
        peak_anomaly_vs_mean=peak_anomaly_vs_mean,
        z_score=z_score,
        exceeds_p90_days=exceeds_p90_days,
        reference_note=_ERA5_REFERENCE_NOTE,
    )


def build_forecast_explanation(
    variable_id: str,
    variable_forecast: VariableForecast,
    blending_method: ForecastBlendingMethod,
    disagreement: VariableDisagreementSummary,
    anomaly: ClimatologyAnomalySummary | None = None,
    bias_offset: float | None = None,
) -> VariableExplanation:
    """Assemble factual weight-concentration, bias, uncertainty, and baseline headline summary."""
    weights = variable_forecast.weights
    positive_items = [
        (model_id, float(weight))
        for model_id, weight in weights.items()
        if weight > 0.0
    ]

    model_rank = {model_id: idx for idx, model_id in enumerate(_MODEL_ORDER)}
    if positive_items:
        top_model_id, top_model_weight = max(
            positive_items,
            key=lambda item: (item[1], -model_rank.get(item[0], len(_MODEL_ORDER))),
        )
        top_model_name = _MODEL_NAMES.get(top_model_id, top_model_id)
        hhi = sum(float(w) * float(w) for w in weights.values())
    else:
        top_model_id = None
        top_model_name = None
        top_model_weight = 0.0
        hhi = 0.0

    widths_80 = [
        float(pt.uncertainty.width_80)
        for pt in variable_forecast.blended
        if pt.uncertainty is not None
    ]
    mean_width_80 = (sum(widths_80) / len(widths_80)) if widths_80 else None

    label, unit = _VAR_META.get(variable_id, (variable_id, variable_forecast.variable.unit))
    method_label = _METHOD_LABELS.get(blending_method, blending_method)

    if top_model_id is None:
        headline = f"No model data available for {label.lower()} under {method_label}."
    else:
        clauses = [
            f"{method_label} led by {top_model_name} ({top_model_weight:.0%} weight, HHI {hhi:.2f})"
        ]
        if bias_offset is not None:
            clauses.append(f"with {bias_offset:+.2f} {unit} bias offset")
        if disagreement.overall_level is not None and disagreement.mean_spread is not None:
            clauses.append(
                f"{disagreement.overall_level} model disagreement (mean spread {disagreement.mean_spread:.1f} {unit})"
            )
        if mean_width_80 is not None:
            clauses.append(f"mean 80% CI width {mean_width_80:.1f} {unit}")
        if anomaly is not None and anomaly.anomaly_vs_mean is not None:
            clauses.append(
                f"{anomaly.anomaly_vs_mean:+.1f} {unit} vs {anomaly.season} 2026 ERA5 mean"
            )
        headline = ", ".join(clauses) + "."

    return VariableExplanation(
        variable_id=variable_id,
        blending_method=blending_method,
        top_model_id=top_model_id,
        top_model_name=top_model_name,
        top_model_weight=top_model_weight,
        weight_concentration_hhi=hhi,
        bias_correction_applied=bias_offset,
        mean_uncertainty_width_80=mean_width_80,
        headline=headline,
    )


def analyze_forecast_intelligence(
    *,
    latitude: float,
    longitude: float,
    elevation: float | None,
    dates: Sequence[str],
    variables: Mapping[str, VariableForecast],
    blending_method: ForecastBlendingMethod,
    seasonal_baselines: Mapping[str, SeasonalReferenceStats] | None = None,
    bias_offsets: Mapping[str, float | None] | None = None,
) -> ForecastIntelligence:
    """Compute full post-blend terrain advisories, disagreement diagnostics, anomalies, and explanations."""
    macro_region = resolve_nearest_macro_region(latitude, longitude)
    terrain_regime = classify_terrain_regime(latitude, longitude, elevation, macro_region)

    disagreement_by_var: dict[str, VariableDisagreementSummary] = {
        var_id: analyze_model_disagreement(dates, var_forecast, var_id)
        for var_id, var_forecast in variables.items()
    }

    anomalies_by_var: dict[str, ClimatologyAnomalySummary] | None = None
    if seasonal_baselines:
        computed_anomalies = {
            var_id: build_climatology_anomaly(var_id, variables[var_id], stats)
            for var_id, stats in seasonal_baselines.items()
            if var_id in variables
        }
        anomalies_by_var = computed_anomalies or None

    temp_baseline = anomalies_by_var.get("temp") if anomalies_by_var else None
    advisories = evaluate_imd_advisories(
        dates=dates,
        variables=variables,
        terrain_regime=terrain_regime,
        climatology_baseline=temp_baseline,
    )

    explanations_by_var: dict[str, VariableExplanation] = {
        var_id: build_forecast_explanation(
            variable_id=var_id,
            variable_forecast=var_forecast,
            blending_method=blending_method,
            disagreement=disagreement_by_var[var_id],
            anomaly=anomalies_by_var.get(var_id) if anomalies_by_var else None,
            bias_offset=(bias_offsets or {}).get(var_id),
        )
        for var_id, var_forecast in variables.items()
    }

    return ForecastIntelligence(
        terrain_regime=terrain_regime,
        nearest_macro_region=macro_region,
        advisories=advisories,
        disagreement=disagreement_by_var,
        anomalies=anomalies_by_var,
        explanations=explanations_by_var,
    )
