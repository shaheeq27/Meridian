from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import TypeVar

from sqlalchemy import Select, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import BLENDING_METHOD, FORECAST_MODELS, WEATHER_VARIABLES
from app.data.db_models import (
    BlendedForecastORM,
    DailyObservationORM,
    ForecastRunORM,
    LocationORM,
    ModelPredictionORM,
)
from app.forecasting.metrics import (
    IMD_SEASON_ORDER,
    IMDSeason,
    compute_verification_metrics,
    get_imd_season,
)
from app.models.verification import (
    ForecasterKind,
    ForecasterVerificationRow,
    LeadTimeVerificationGroup,
    RegionVerificationGroup,
    SeasonVerificationGroup,
    VerificationByLeadTimeResponse,
    VerificationByRegionResponse,
    VerificationBySeasonResponse,
    VerificationFilters,
    VerificationSummaryResponse,
)
from app.models.weather import VariableMetadata

EQUAL_WEIGHT_ENSEMBLE_ID = "equal_weight_ensemble"

_T = TypeVar("_T")
_GroupKeyT = TypeVar("_GroupKeyT")

_FORECASTER_CATALOG: tuple[tuple[str, str, ForecasterKind], ...] = (
    *((spec.id, spec.name, "model") for spec in FORECAST_MODELS),
    (EQUAL_WEIGHT_ENSEMBLE_ID, "Equal-Weight Mean", "ensemble_baseline"),
    (BLENDING_METHOD, "Consensus MAD Baseline", "blended"),
)

_VARIABLES_BY_ID = {
    spec.id: VariableMetadata(
        id=spec.id,
        api_key=spec.api_key,
        label=spec.label,
        unit=spec.unit,
    )
    for spec in WEATHER_VARIABLES
}


@dataclass(frozen=True)
class _MatchedModelRow:
    run_id: int
    valid_date: date
    lead_time_days: int
    station_code: str | None
    macro_region: str | None
    provider: str
    model_id: str
    predicted_value: float
    observed_value: float


@dataclass(frozen=True)
class _MatchedBlendedRow:
    run_id: int
    valid_date: date
    lead_time_days: int
    station_code: str | None
    macro_region: str | None
    provider: str
    blending_method: str
    blended_value: float
    observed_value: float


@dataclass
class _GroupAccumulator:
    model_pairs: dict[str, list[tuple[float, float]]]
    blended_pairs: dict[str, list[tuple[float, float]]]
    ensemble_preds: dict[tuple[int, date], list[float]]
    ensemble_obs: dict[tuple[int, date], float]
    matched_cases: set[tuple[int, date]]
    valid_dates: list[date]
    providers: set[str]
    station_codes: set[str]

    @classmethod
    def create(cls) -> "_GroupAccumulator":
        return cls(
            model_pairs=defaultdict(list),
            blended_pairs=defaultdict(list),
            ensemble_preds=defaultdict(list),
            ensemble_obs={},
            matched_cases=set(),
            valid_dates=[],
            providers=set(),
            station_codes=set(),
        )


def _apply_common_filters(
    stmt: Select[_T],
    prediction_cls: type[ModelPredictionORM] | type[BlendedForecastORM],
    filters: VerificationFilters,
) -> Select[_T]:
    stmt = stmt.where(
        ForecastRunORM.status == "succeeded",
        prediction_cls.variable_id == filters.variable,
    )
    if filters.station_code is not None:
        stmt = stmt.where(LocationORM.station_code == filters.station_code)
    if filters.macro_region is not None:
        stmt = stmt.where(LocationORM.macro_region == filters.macro_region)
    if filters.lead_time_days is not None:
        stmt = stmt.where(prediction_cls.lead_time_days == filters.lead_time_days)
    if filters.start_date is not None:
        stmt = stmt.where(prediction_cls.valid_date >= filters.start_date)
    if filters.end_date is not None:
        stmt = stmt.where(prediction_cls.valid_date <= filters.end_date)
    if filters.provider is not None:
        stmt = stmt.where(ForecastRunORM.provider == filters.provider)
    return stmt


def _build_forecaster_rows(acc: _GroupAccumulator) -> list[ForecasterVerificationRow]:
    ensemble_pairs = [
        (sum(preds) / len(preds), acc.ensemble_obs[key])
        for key, preds in acc.ensemble_preds.items()
    ]

    rows: list[ForecasterVerificationRow] = []
    for forecaster_id, forecaster_name, kind in _FORECASTER_CATALOG:
        if kind == "model":
            pairs = acc.model_pairs.get(forecaster_id, [])
        elif kind == "ensemble_baseline":
            pairs = ensemble_pairs
        else:
            pairs = acc.blended_pairs.get(forecaster_id, [])

        metrics = compute_verification_metrics(pairs)
        rows.append(
            ForecasterVerificationRow(
                forecaster_id=forecaster_id,
                forecaster_name=forecaster_name,
                kind=kind,
                sample_count=metrics.sample_count,
                rmse=metrics.rmse,
                mae=metrics.mae,
                mbe=metrics.mbe,
                correlation=metrics.correlation,
            )
        )

    rows.sort(
        key=lambda row: (
            row.rmse is None,
            row.rmse if row.rmse is not None else float("inf"),
            row.forecaster_id,
        )
    )
    return rows


def _resolve_provider_metadata(
    filters: VerificationFilters,
    providers: list[str],
) -> tuple[str | None, list[str]]:
    resolved_provider = (
        filters.provider
        if filters.provider is not None
        else (providers[0] if len(providers) == 1 else None)
    )
    return resolved_provider, providers


def _overall_metadata(
    filters: VerificationFilters,
    model_rows: list[_MatchedModelRow],
    blended_rows: list[_MatchedBlendedRow],
) -> tuple[str | None, list[str], date | None, date | None, int]:
    all_cases: set[tuple[int, date]] = set()
    all_dates: list[date] = []
    all_providers: set[str] = set()

    for mrow in model_rows:
        all_cases.add((mrow.run_id, mrow.valid_date))
        all_dates.append(mrow.valid_date)
        all_providers.add(mrow.provider)
    for brow in blended_rows:
        all_cases.add((brow.run_id, brow.valid_date))
        all_dates.append(brow.valid_date)
        all_providers.add(brow.provider)

    providers = sorted(all_providers)
    resolved_provider, _ = _resolve_provider_metadata(filters, providers)
    date_min = min(all_dates) if all_dates else None
    date_max = max(all_dates) if all_dates else None
    return resolved_provider, providers, date_min, date_max, len(all_cases)


def _group_records(
    model_rows: list[_MatchedModelRow],
    blended_rows: list[_MatchedBlendedRow],
    key_fn: Callable[[_MatchedModelRow | _MatchedBlendedRow], _GroupKeyT],
) -> dict[_GroupKeyT, _GroupAccumulator]:
    grouped: dict[_GroupKeyT, _GroupAccumulator] = {}

    def get_acc(key: _GroupKeyT) -> _GroupAccumulator:
        acc = grouped.get(key)
        if acc is None:
            acc = _GroupAccumulator.create()
            grouped[key] = acc
        return acc

    for mrow in model_rows:
        key = key_fn(mrow)
        acc = get_acc(key)
        case_key = (mrow.run_id, mrow.valid_date)
        acc.model_pairs[mrow.model_id].append((mrow.predicted_value, mrow.observed_value))
        acc.ensemble_preds[case_key].append(mrow.predicted_value)
        acc.ensemble_obs[case_key] = mrow.observed_value
        acc.matched_cases.add(case_key)
        acc.valid_dates.append(mrow.valid_date)
        acc.providers.add(mrow.provider)
        if mrow.station_code is not None:
            acc.station_codes.add(mrow.station_code)

    for brow in blended_rows:
        key = key_fn(brow)
        acc = get_acc(key)
        case_key = (brow.run_id, brow.valid_date)
        acc.blended_pairs[brow.blending_method].append((brow.blended_value, brow.observed_value))
        acc.matched_cases.add(case_key)
        acc.valid_dates.append(brow.valid_date)
        acc.providers.add(brow.provider)
        if brow.station_code is not None:
            acc.station_codes.add(brow.station_code)

    return grouped


class VerificationRepository:
    """Async repository aligning stored forecasts with observations strictly by (location_id, valid_date, variable_id)."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def _fetch_matched_rows(
        self,
        filters: VerificationFilters,
    ) -> tuple[list[_MatchedModelRow], list[_MatchedBlendedRow]]:
        model_stmt = (
            select(
                ForecastRunORM.id,
                ModelPredictionORM.valid_date,
                ModelPredictionORM.lead_time_days,
                LocationORM.station_code,
                LocationORM.macro_region,
                ForecastRunORM.provider,
                ModelPredictionORM.model_id,
                ModelPredictionORM.predicted_value,
                DailyObservationORM.observed_value,
            )
            .join(ForecastRunORM, ModelPredictionORM.run_id == ForecastRunORM.id)
            .join(LocationORM, ForecastRunORM.location_id == LocationORM.id)
            .join(
                DailyObservationORM,
                (DailyObservationORM.location_id == ForecastRunORM.location_id)
                & (DailyObservationORM.valid_date == ModelPredictionORM.valid_date)
                & (DailyObservationORM.variable_id == ModelPredictionORM.variable_id)
                & (DailyObservationORM.source == filters.observation_source),
            )
            .where(
                ModelPredictionORM.predicted_value.is_not(None),
                DailyObservationORM.observed_value.is_not(None),
            )
        )
        model_stmt = _apply_common_filters(model_stmt, ModelPredictionORM, filters)

        blended_stmt = (
            select(
                ForecastRunORM.id,
                BlendedForecastORM.valid_date,
                BlendedForecastORM.lead_time_days,
                LocationORM.station_code,
                LocationORM.macro_region,
                ForecastRunORM.provider,
                ForecastRunORM.blending_method,
                BlendedForecastORM.blended_value,
                DailyObservationORM.observed_value,
            )
            .join(ForecastRunORM, BlendedForecastORM.run_id == ForecastRunORM.id)
            .join(LocationORM, ForecastRunORM.location_id == LocationORM.id)
            .join(
                DailyObservationORM,
                (DailyObservationORM.location_id == ForecastRunORM.location_id)
                & (DailyObservationORM.valid_date == BlendedForecastORM.valid_date)
                & (DailyObservationORM.variable_id == BlendedForecastORM.variable_id)
                & (DailyObservationORM.source == filters.observation_source),
            )
            .where(
                ForecastRunORM.blending_method == BLENDING_METHOD,
                BlendedForecastORM.blended_value.is_not(None),
                DailyObservationORM.observed_value.is_not(None),
            )
        )
        blended_stmt = _apply_common_filters(blended_stmt, BlendedForecastORM, filters)

        model_result = await self._session.execute(model_stmt)
        blended_result = await self._session.execute(blended_stmt)

        model_rows = [
            _MatchedModelRow(
                run_id=row.id,
                valid_date=row.valid_date,
                lead_time_days=row.lead_time_days,
                station_code=row.station_code,
                macro_region=row.macro_region,
                provider=row.provider,
                model_id=row.model_id,
                predicted_value=row.predicted_value,
                observed_value=row.observed_value,
            )
            for row in model_result
            if filters.season is None or get_imd_season(row.valid_date) == filters.season
        ]

        blended_rows = [
            _MatchedBlendedRow(
                run_id=row.id,
                valid_date=row.valid_date,
                lead_time_days=row.lead_time_days,
                station_code=row.station_code,
                macro_region=row.macro_region,
                provider=row.provider,
                blending_method=row.blending_method,
                blended_value=row.blended_value,
                observed_value=row.observed_value,
            )
            for row in blended_result
            if filters.season is None or get_imd_season(row.valid_date) == filters.season
        ]

        return model_rows, blended_rows

    async def get_summary(
        self,
        filters: VerificationFilters,
    ) -> VerificationSummaryResponse:
        """Return overall verification leaderboard across all 8 forecasters."""
        model_rows, blended_rows = await self._fetch_matched_rows(filters)
        resolved_provider, providers, date_min, date_max, sample_count = _overall_metadata(
            filters, model_rows, blended_rows
        )
        grouped = _group_records(model_rows, blended_rows, lambda _row: "all")
        acc = grouped.get("all") or _GroupAccumulator.create()

        return VerificationSummaryResponse(
            variable=_VARIABLES_BY_ID[filters.variable],
            observation_source=filters.observation_source,
            forecast_provider=resolved_provider,
            forecast_providers=providers,
            matched_date_min=date_min,
            matched_date_max=date_max,
            sample_count=sample_count,
            filters=filters,
            forecasters=_build_forecaster_rows(acc),
        )

    async def get_by_lead_time(
        self,
        filters: VerificationFilters,
    ) -> VerificationByLeadTimeResponse:
        """Return verification metrics grouped by lead_time_days."""
        model_rows, blended_rows = await self._fetch_matched_rows(filters)
        resolved_provider, providers, date_min, date_max, sample_count = _overall_metadata(
            filters, model_rows, blended_rows
        )
        grouped = _group_records(
            model_rows,
            blended_rows,
            lambda row: row.lead_time_days,
        )

        groups = [
            LeadTimeVerificationGroup(
                lead_time_days=lead_day,
                sample_count=len(acc.matched_cases),
                matched_date_min=min(acc.valid_dates) if acc.valid_dates else None,
                matched_date_max=max(acc.valid_dates) if acc.valid_dates else None,
                forecast_providers=sorted(acc.providers),
                forecasters=_build_forecaster_rows(acc),
            )
            for lead_day, acc in sorted(grouped.items(), key=lambda item: item[0])
        ]

        return VerificationByLeadTimeResponse(
            variable=_VARIABLES_BY_ID[filters.variable],
            observation_source=filters.observation_source,
            forecast_provider=resolved_provider,
            forecast_providers=providers,
            matched_date_min=date_min,
            matched_date_max=date_max,
            sample_count=sample_count,
            filters=filters,
            groups=groups,
        )

    async def get_by_region(
        self,
        filters: VerificationFilters,
    ) -> VerificationByRegionResponse:
        """Return verification metrics grouped by benchmark macro_region."""
        model_rows, blended_rows = await self._fetch_matched_rows(filters)
        resolved_provider, providers, date_min, date_max, sample_count = _overall_metadata(
            filters, model_rows, blended_rows
        )
        grouped = _group_records(
            model_rows,
            blended_rows,
            lambda row: row.macro_region or "Unassigned",
        )

        groups = [
            RegionVerificationGroup(
                macro_region=macro_region,
                station_codes=sorted(acc.station_codes),
                sample_count=len(acc.matched_cases),
                matched_date_min=min(acc.valid_dates) if acc.valid_dates else None,
                matched_date_max=max(acc.valid_dates) if acc.valid_dates else None,
                forecast_providers=sorted(acc.providers),
                forecasters=_build_forecaster_rows(acc),
            )
            for macro_region, acc in sorted(grouped.items(), key=lambda item: item[0])
        ]

        return VerificationByRegionResponse(
            variable=_VARIABLES_BY_ID[filters.variable],
            observation_source=filters.observation_source,
            forecast_provider=resolved_provider,
            forecast_providers=providers,
            matched_date_min=date_min,
            matched_date_max=date_max,
            sample_count=sample_count,
            filters=filters,
            groups=groups,
        )

    async def get_by_season(
        self,
        filters: VerificationFilters,
    ) -> VerificationBySeasonResponse:
        """Return verification metrics grouped by IMD season."""
        model_rows, blended_rows = await self._fetch_matched_rows(filters)
        resolved_provider, providers, date_min, date_max, sample_count = _overall_metadata(
            filters, model_rows, blended_rows
        )
        grouped: dict[IMDSeason, _GroupAccumulator] = _group_records(
            model_rows,
            blended_rows,
            lambda row: get_imd_season(row.valid_date),
        )

        season_rank = {season: idx for idx, season in enumerate(IMD_SEASON_ORDER)}
        groups = [
            SeasonVerificationGroup(
                season=season,
                sample_count=len(acc.matched_cases),
                matched_date_min=min(acc.valid_dates) if acc.valid_dates else None,
                matched_date_max=max(acc.valid_dates) if acc.valid_dates else None,
                forecast_providers=sorted(acc.providers),
                forecasters=_build_forecaster_rows(acc),
            )
            for season, acc in sorted(grouped.items(), key=lambda item: season_rank[item[0]])
        ]

        return VerificationBySeasonResponse(
            variable=_VARIABLES_BY_ID[filters.variable],
            observation_source=filters.observation_source,
            forecast_provider=resolved_provider,
            forecast_providers=providers,
            matched_date_min=date_min,
            matched_date_max=date_max,
            sample_count=sample_count,
            filters=filters,
            groups=groups,
        )
