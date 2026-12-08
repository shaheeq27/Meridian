from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
import math
from typing import Final

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import FORECAST_MODELS, WEATHER_VARIABLES, get_settings
from app.data.db_models import (
    BlendedForecastORM,
    DailyObservationORM,
    ForecastRunORM,
    LocationORM,
    ModelPredictionORM,
)
from app.data.seed_locations import BENCHMARK_LOCATIONS
from app.forecasting.metrics import IMD_SEASON_ORDER, IMDSeason, get_imd_season

MODEL_IDS: Final[tuple[str, ...]] = tuple(spec.id for spec in FORECAST_MODELS)
MACRO_REGIONS: Final[tuple[str, ...]] = tuple(
    sorted({spec.macro_region for spec in BENCHMARK_LOCATIONS})
)
LEAD_BUCKETS: Final[tuple[str, ...]] = ("0-1", "2-3", "4-6")

FEATURE_NAMES: Final[tuple[str, ...]] = (
    *(f"model_{model_id}" for model_id in MODEL_IDS),
    *(f"missing_{model_id}" for model_id in MODEL_IDS),
    "ensemble_mean",
    "ensemble_std",
    "ensemble_min",
    "ensemble_max",
    "aifs_minus_mean",
    "lead_time_days",
    "doy_sin",
    "doy_cos",
    "latitude",
    "longitude",
    *(f"region_{region}" for region in MACRO_REGIONS),
    *(f"season_{season}" for season in IMD_SEASON_ORDER),
)


def lead_time_to_bucket(lead_time_days: int) -> str:
    """Map an integer lead time (0..6) to the canonical adaptation bucket."""
    if lead_time_days <= 1:
        return "0-1"
    if lead_time_days <= 3:
        return "2-3"
    return "4-6"


def resolve_nearest_macro_region(
    latitude: float,
    longitude: float,
    *,
    max_deg_distance: float = 12.0,
) -> str | None:
    """Resolve nearest Indian benchmark macro-region within `max_deg_distance` degrees."""
    best_region: str | None = None
    best_dist = float("inf")
    for spec in BENCHMARK_LOCATIONS:
        dist = math.hypot(latitude - spec.latitude, longitude - spec.longitude)
        if dist < best_dist:
            best_dist = dist
            best_region = spec.macro_region
    if best_dist <= max_deg_distance:
        return best_region
    return None


@dataclass(frozen=True, slots=True)
class AlignedForecastRow:
    """Single historical or live forecast-target sample with per-model values and metadata."""

    location_id: int | None
    station_code: str | None
    macro_region: str | None
    latitude: float
    longitude: float
    run_local_date: date
    valid_date: date
    lead_time_days: int
    season: IMDSeason
    variable_id: str
    observed_value: float | None
    model_values: dict[str, float | None]
    consensus_mad_baseline: float | None
    equal_weight_ensemble: float | None


@dataclass(frozen=True, slots=True)
class VariableFeatureBatch:
    """Vectorized model prediction matrices and contextual features for one variable."""

    variable_id: str
    feature_names: tuple[str, ...]
    X: np.ndarray
    X_models_raw: np.ndarray
    X_models_imputed: np.ndarray
    X_missing_mask: np.ndarray
    y: np.ndarray
    rows: list[AlignedForecastRow]


async def load_aligned_dataset(
    session: AsyncSession,
    *,
    provider: str | None = None,
    observation_source: str | None = None,
    variable_id: str | None = None,
) -> dict[str, list[AlignedForecastRow]]:
    """Load aligned model predictions, baselines, and observations grouped by variable."""
    settings = get_settings()
    resolved_provider = provider or settings.previous_runs_provider_name
    resolved_obs_source = observation_source or settings.default_observation_source

    base_stmt = (
        select(
            ForecastRunORM.id,
            ForecastRunORM.location_id,
            LocationORM.station_code,
            LocationORM.macro_region,
            LocationORM.latitude,
            LocationORM.longitude,
            ForecastRunORM.run_local_date,
            BlendedForecastORM.valid_date,
            BlendedForecastORM.lead_time_days,
            BlendedForecastORM.variable_id,
            DailyObservationORM.observed_value,
            BlendedForecastORM.blended_value,
        )
        .join(ForecastRunORM, BlendedForecastORM.run_id == ForecastRunORM.id)
        .join(LocationORM, ForecastRunORM.location_id == LocationORM.id)
        .join(
            DailyObservationORM,
            (DailyObservationORM.location_id == ForecastRunORM.location_id)
            & (DailyObservationORM.valid_date == BlendedForecastORM.valid_date)
            & (DailyObservationORM.variable_id == BlendedForecastORM.variable_id)
            & (DailyObservationORM.source == resolved_obs_source),
        )
        .where(
            ForecastRunORM.status == "succeeded",
            ForecastRunORM.provider == resolved_provider,
            DailyObservationORM.observed_value.is_not(None),
        )
    )
    if variable_id is not None:
        base_stmt = base_stmt.where(BlendedForecastORM.variable_id == variable_id)

    preds_stmt = (
        select(
            ModelPredictionORM.run_id,
            ModelPredictionORM.valid_date,
            ModelPredictionORM.variable_id,
            ModelPredictionORM.model_id,
            ModelPredictionORM.predicted_value,
        )
        .join(ForecastRunORM, ModelPredictionORM.run_id == ForecastRunORM.id)
        .where(
            ForecastRunORM.status == "succeeded",
            ForecastRunORM.provider == resolved_provider,
        )
    )
    if variable_id is not None:
        preds_stmt = preds_stmt.where(ModelPredictionORM.variable_id == variable_id)

    base_result = await session.execute(base_stmt)
    preds_result = await session.execute(preds_stmt)

    preds_by_key: dict[tuple[int, date, str], dict[str, float | None]] = defaultdict(dict)
    for run_id, valid_d, var_id, model_id, pred_val in preds_result:
        preds_by_key[(run_id, valid_d, var_id)][model_id] = pred_val

    rows_by_var: dict[str, list[AlignedForecastRow]] = {
        spec.id: [] for spec in WEATHER_VARIABLES if variable_id is None or spec.id == variable_id
    }

    for (
        run_id,
        location_id,
        station_code,
        macro_region,
        latitude,
        longitude,
        run_local_d,
        valid_d,
        lead_days,
        var_id,
        obs_val,
        consensus_val,
    ) in base_result:
        model_map_raw = preds_by_key.get((run_id, valid_d, var_id), {})
        model_values = {model_id: model_map_raw.get(model_id) for model_id in MODEL_IDS}
        avail = [val for val in model_values.values() if val is not None]
        if not avail or obs_val is None:
            continue

        eq_mean = float(sum(avail) / len(avail))
        rows_by_var.setdefault(var_id, []).append(
            AlignedForecastRow(
                location_id=location_id,
                station_code=station_code,
                macro_region=macro_region,
                latitude=float(latitude),
                longitude=float(longitude),
                run_local_date=run_local_d,
                valid_date=valid_d,
                lead_time_days=int(lead_days),
                season=get_imd_season(valid_d),
                variable_id=var_id,
                observed_value=float(obs_val),
                model_values=model_values,
                consensus_mad_baseline=float(consensus_val) if consensus_val is not None else None,
                equal_weight_ensemble=eq_mean,
            )
        )

    for var_rows in rows_by_var.values():
        var_rows.sort(
            key=lambda row: (
                row.valid_date,
                row.location_id or 0,
                row.lead_time_days,
                row.run_local_date,
            )
        )

    return rows_by_var


def rows_from_live_forecast(
    *,
    variable_id: str,
    latitude: float,
    longitude: float,
    run_local_date: date,
    dates: list[str],
    model_predictions: dict[str, list[float | None]],
    macro_region: str | None = None,
) -> list[AlignedForecastRow]:
    """Construct `AlignedForecastRow` items from live forecast payloads for inference."""
    resolved_region = (
        macro_region
        if macro_region is not None
        else resolve_nearest_macro_region(latitude, longitude)
    )
    rows: list[AlignedForecastRow] = []
    for day_idx, date_str in enumerate(dates):
        valid_d = date.fromisoformat(date_str)
        lead_days = max(0, (valid_d - run_local_date).days)
        model_values = {
            model_id: model_predictions.get(model_id, [None] * len(dates))[day_idx]
            for model_id in MODEL_IDS
        }
        avail = [val for val in model_values.values() if val is not None]
        eq_mean = float(sum(avail) / len(avail)) if avail else None
        rows.append(
            AlignedForecastRow(
                location_id=None,
                station_code=None,
                macro_region=resolved_region,
                latitude=float(latitude),
                longitude=float(longitude),
                run_local_date=run_local_date,
                valid_date=valid_d,
                lead_time_days=lead_days,
                season=get_imd_season(valid_d),
                variable_id=variable_id,
                observed_value=None,
                model_values=model_values,
                consensus_mad_baseline=None,
                equal_weight_ensemble=eq_mean,
            )
        )
    return rows


def build_feature_batch(
    variable_id: str,
    rows: Sequence[AlignedForecastRow],
) -> VariableFeatureBatch:
    """Convert aligned samples into deterministic NumPy feature and target arrays."""
    row_list = list(rows)
    n = len(row_list)
    num_models = len(MODEL_IDS)
    num_features = len(FEATURE_NAMES)

    if n == 0:
        return VariableFeatureBatch(
            variable_id=variable_id,
            feature_names=FEATURE_NAMES,
            X=np.empty((0, num_features), dtype=np.float64),
            X_models_raw=np.empty((0, num_models), dtype=np.float64),
            X_models_imputed=np.empty((0, num_models), dtype=np.float64),
            X_missing_mask=np.empty((0, num_models), dtype=np.float64),
            y=np.empty((0,), dtype=np.float64),
            rows=row_list,
        )

    region_to_idx = {region: idx for idx, region in enumerate(MACRO_REGIONS)}
    season_to_idx = {season: idx for idx, season in enumerate(IMD_SEASON_ORDER)}
    aifs_idx = MODEL_IDS.index("ecmwf_aifs025_single")

    X_models_raw = np.full((n, num_models), np.nan, dtype=np.float64)
    X_models_imputed = np.full((n, num_models), np.nan, dtype=np.float64)
    X_missing_mask = np.zeros((n, num_models), dtype=np.float64)
    X = np.zeros((n, num_features), dtype=np.float64)
    y = np.full((n,), np.nan, dtype=np.float64)

    for row_idx, row in enumerate(row_list):
        if row.observed_value is not None:
            y[row_idx] = float(row.observed_value)

        raw_vals = np.array(
            [
                np.nan if row.model_values.get(m) is None else float(row.model_values[m])  # type: ignore[arg-type]
                for m in MODEL_IDS
            ],
            dtype=np.float64,
        )
        missing_flags = np.isnan(raw_vals).astype(np.float64)
        valid_mask = ~np.isnan(raw_vals)

        X_models_raw[row_idx] = raw_vals
        X_missing_mask[row_idx] = missing_flags

        if np.any(valid_mask):
            avail = raw_vals[valid_mask]
            ens_mean = float(np.mean(avail))
            ens_std = float(np.std(avail))
            ens_min = float(np.min(avail))
            ens_max = float(np.max(avail))
            imputed = np.where(valid_mask, raw_vals, ens_mean)
            aifs_diff = float(raw_vals[aifs_idx] - ens_mean) if valid_mask[aifs_idx] else np.nan
        else:
            ens_mean = np.nan
            ens_std = np.nan
            ens_min = np.nan
            ens_max = np.nan
            imputed = np.full((num_models,), np.nan, dtype=np.float64)
            aifs_diff = np.nan

        X_models_imputed[row_idx] = imputed

        # Assemble 31 features matching FEATURE_NAMES order.
        col = 0
        X[row_idx, col : col + num_models] = raw_vals
        col += num_models
        X[row_idx, col : col + num_models] = missing_flags
        col += num_models

        X[row_idx, col : col + 5] = [ens_mean, ens_std, ens_min, ens_max, aifs_diff]
        col += 5

        doy = float(row.valid_date.timetuple().tm_yday)
        angle = 2.0 * math.pi * doy / 365.25
        X[row_idx, col : col + 5] = [
            float(row.lead_time_days),
            math.sin(angle),
            math.cos(angle),
            float(row.latitude),
            float(row.longitude),
        ]
        col += 5

        if row.macro_region in region_to_idx:
            X[row_idx, col + region_to_idx[row.macro_region]] = 1.0
        col += len(MACRO_REGIONS)

        if row.season in season_to_idx:
            X[row_idx, col + season_to_idx[row.season]] = 1.0

    return VariableFeatureBatch(
        variable_id=variable_id,
        feature_names=FEATURE_NAMES,
        X=X,
        X_models_raw=X_models_raw,
        X_models_imputed=X_models_imputed,
        X_missing_mask=X_missing_mask,
        y=y,
        rows=row_list,
    )
