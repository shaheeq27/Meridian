from collections import defaultdict
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import (
    BLENDING_METHOD,
    FORECAST_MODELS,
    MODEL_PRIORS,
    WEATHER_PROVIDER,
    WEATHER_VARIABLES,
)
from app.data.db_models import (
    BlendedForecastORM,
    ForecastRunORM,
    LocationORM,
    ModelPredictionORM,
    RunModelWeightORM,
)
from app.forecasting.blending import blend_variable
from app.models.weather import ForecastResponse, VariableForecast, VariableMetadata


def compute_run_local_date(captured_at_utc: datetime, tz_name: str) -> date:
    """Convert a UTC capture timestamp into the location's local calendar date."""
    aware_utc = (
        captured_at_utc.replace(tzinfo=timezone.utc)
        if captured_at_utc.tzinfo is None
        else captured_at_utc.astimezone(timezone.utc)
    )
    return aware_utc.astimezone(ZoneInfo(tz_name)).date()


class ForecastHistoryRepository:
    """Async repository for immutable historical forecast snapshots and queries."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def list_benchmark_locations(
        self,
        *,
        active_only: bool = True,
        station_code: str | None = None,
    ) -> list[LocationORM]:
        """Return benchmark locations ordered by primary key."""
        stmt = select(LocationORM).where(LocationORM.is_benchmark.is_(True))
        if active_only:
            stmt = stmt.where(LocationORM.is_active.is_(True))
        if station_code is not None:
            stmt = stmt.where(LocationORM.station_code == station_code.strip().upper())
        stmt = stmt.order_by(LocationORM.id.asc())
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_location_by_station_code(self, station_code: str) -> LocationORM | None:
        """Fetch a single location by its station code."""
        result = await self._session.execute(
            select(LocationORM).where(LocationORM.station_code == station_code.strip().upper())
        )
        return result.scalar_one_or_none()

    async def list_succeeded_run_dates(self, location_id: int, provider: str) -> set[date]:
        """Return existing succeeded `run_local_date` values for a location and provider."""
        result = await self._session.execute(
            select(ForecastRunORM.run_local_date)
            .where(
                ForecastRunORM.location_id == location_id,
                ForecastRunORM.provider == provider,
                ForecastRunORM.status == "succeeded",
            )
            .distinct()
        )
        return set(result.scalars().all())

    async def get_existing_run_dates_map(
        self,
        location_id: int,
        provider: str,
    ) -> dict[date, tuple[int, set[date]]]:
        """Return `{run_local_date: (run_id, set_of_valid_dates)}` for succeeded runs."""
        runs_result = await self._session.execute(
            select(ForecastRunORM.id, ForecastRunORM.run_local_date)
            .where(
                ForecastRunORM.location_id == location_id,
                ForecastRunORM.provider == provider,
                ForecastRunORM.status == "succeeded",
            )
            .order_by(ForecastRunORM.id.asc())
        )
        run_id_by_date: dict[date, int] = {}
        run_ids: list[int] = []
        for run_id, run_local_date in runs_result:
            run_id_by_date[run_local_date] = run_id
            run_ids.append(run_id)

        if not run_ids:
            return {}

        preds_result = await self._session.execute(
            select(ModelPredictionORM.run_id, ModelPredictionORM.valid_date)
            .where(ModelPredictionORM.run_id.in_(run_ids))
            .distinct()
        )
        dates_by_run_id: dict[int, set[date]] = defaultdict(set)
        for run_id, valid_date in preds_result:
            dates_by_run_id[run_id].add(valid_date)

        return {
            run_local_date: (run_id, dates_by_run_id.get(run_id, set()))
            for run_local_date, run_id in run_id_by_date.items()
        }

    @staticmethod
    def _build_child_rows(
        *,
        run_id: int,
        run_local_date: date,
        valid_dates: list[date],
        variables: dict[str, VariableForecast],
        model_priors: dict[str, float],
    ) -> tuple[list[RunModelWeightORM], list[ModelPredictionORM], list[BlendedForecastORM]]:
        lead_times = [(valid_d - run_local_date).days for valid_d in valid_dates]
        weight_rows: list[RunModelWeightORM] = []
        prediction_rows: list[ModelPredictionORM] = []
        blended_rows: list[BlendedForecastORM] = []

        for var_id, var_forecast in variables.items():
            for model_id, series in var_forecast.models.items():
                weight_rows.append(
                    RunModelWeightORM(
                        run_id=run_id,
                        variable_id=var_id,
                        model_id=model_id,
                        prior_weight=model_priors[model_id],
                        assigned_weight=var_forecast.weights[model_id],
                    )
                )
                for day_idx, predicted_value in enumerate(series):
                    prediction_rows.append(
                        ModelPredictionORM(
                            run_id=run_id,
                            model_id=model_id,
                            variable_id=var_id,
                            valid_date=valid_dates[day_idx],
                            lead_time_days=lead_times[day_idx],
                            predicted_value=predicted_value,
                        )
                    )

            for day_idx, point in enumerate(var_forecast.blended):
                blended_rows.append(
                    BlendedForecastORM(
                        run_id=run_id,
                        variable_id=var_id,
                        valid_date=valid_dates[day_idx],
                        lead_time_days=lead_times[day_idx],
                        blended_value=point.blended,
                        lower_bound=point.lower,
                        upper_bound=point.upper,
                        spread=point.spread,
                        available_models=point.available_models,
                    )
                )

        return weight_rows, prediction_rows, blended_rows

    async def save_forecast_snapshot(
        self,
        location: LocationORM,
        forecast: ForecastResponse,
        batch_id: str,
        *,
        provider: str = WEATHER_PROVIDER,
        model_priors: dict[str, float] = MODEL_PRIORS,
    ) -> ForecastRunORM:
        """Persist a new immutable forecast snapshot atomically without overwriting prior runs."""
        effective_tz = forecast.timezone or location.timezone or "Asia/Kolkata"
        captured_at = (
            forecast.retrieved_at.replace(tzinfo=timezone.utc)
            if forecast.retrieved_at.tzinfo is None
            else forecast.retrieved_at.astimezone(timezone.utc)
        )
        run_local_date = compute_run_local_date(captured_at, effective_tz)

        run = ForecastRunORM(
            batch_id=batch_id,
            location_id=location.id,
            provider=provider,
            blending_method=forecast.blending_method,
            captured_at_utc=captured_at,
            run_local_date=run_local_date,
            timezone=effective_tz,
            forecast_days=forecast.forecast_days,
            status="succeeded",
            error_message=None,
        )
        self._session.add(run)
        await self._session.flush()

        valid_dates = [date.fromisoformat(d) for d in forecast.dates]
        weight_rows, prediction_rows, blended_rows = self._build_child_rows(
            run_id=run.id,
            run_local_date=run_local_date,
            valid_dates=valid_dates,
            variables=forecast.variables,
            model_priors=model_priors,
        )

        self._session.add_all(weight_rows)
        self._session.add_all(prediction_rows)
        self._session.add_all(blended_rows)
        await self._session.commit()
        await self._session.refresh(run)
        return run

    async def merge_forecast_snapshot(
        self,
        *,
        run_id: int,
        forecast: ForecastResponse,
        batch_id: str,
        model_priors: dict[str, float] = MODEL_PRIORS,
    ) -> ForecastRunORM:
        """Merge missing lead dates into a partial historical run and recompute its blend."""
        run = await self._session.get(ForecastRunORM, run_id)
        if run is None:
            raise LookupError(f"Forecast run {run_id} not found.")
        if run.provider == WEATHER_PROVIDER:
            raise ValueError("Live open-meteo forecast snapshots are immutable and cannot be merged.")

        existing_preds = await self._session.execute(
            select(
                ModelPredictionORM.valid_date,
                ModelPredictionORM.variable_id,
                ModelPredictionORM.model_id,
                ModelPredictionORM.predicted_value,
            ).where(ModelPredictionORM.run_id == run_id)
        )
        cells: dict[tuple[date, str, str], float | None] = {
            (valid_d, var_id, model_id): pred_val
            for valid_d, var_id, model_id, pred_val in existing_preds
        }

        incoming_dates = [date.fromisoformat(d) for d in forecast.dates]
        for var_id, var_forecast in forecast.variables.items():
            for model_id, series in var_forecast.models.items():
                for day_idx, valid_d in enumerate(incoming_dates):
                    cells[(valid_d, var_id, model_id)] = series[day_idx]

        merged_dates = sorted({valid_d for valid_d, _var_id, _model_id in cells})
        merged_date_strs = [d.isoformat() for d in merged_dates]

        merged_variables: dict[str, VariableForecast] = {}
        for var_spec in WEATHER_VARIABLES:
            model_predictions = {
                model.id: [cells.get((valid_d, var_spec.id, model.id)) for valid_d in merged_dates]
                for model in FORECAST_MODELS
            }
            weights, blended = blend_variable(
                dates=merged_date_strs,
                model_predictions=model_predictions,
                priors=model_priors,
            )
            merged_variables[var_spec.id] = VariableForecast(
                variable=VariableMetadata(
                    id=var_spec.id,
                    api_key=var_spec.api_key,
                    label=var_spec.label,
                    unit=var_spec.unit,
                ),
                weights=weights,
                models=model_predictions,
                blended=blended,
            )

        await self._session.execute(
            delete(ModelPredictionORM).where(ModelPredictionORM.run_id == run_id)
        )
        await self._session.execute(
            delete(BlendedForecastORM).where(BlendedForecastORM.run_id == run_id)
        )
        await self._session.execute(
            delete(RunModelWeightORM).where(RunModelWeightORM.run_id == run_id)
        )

        weight_rows, prediction_rows, blended_rows = self._build_child_rows(
            run_id=run_id,
            run_local_date=run.run_local_date,
            valid_dates=merged_dates,
            variables=merged_variables,
            model_priors=model_priors,
        )
        run.batch_id = batch_id
        run.forecast_days = len(merged_dates)
        self._session.add_all(weight_rows)
        self._session.add_all(prediction_rows)
        self._session.add_all(blended_rows)
        await self._session.commit()
        await self._session.refresh(run)
        return run

    async def record_failed_run(
        self,
        location: LocationORM,
        batch_id: str,
        error_message: str,
        *,
        forecast_days: int = 7,
        captured_at_utc: datetime | None = None,
        provider: str = WEATHER_PROVIDER,
        blending_method: str = BLENDING_METHOD,
    ) -> ForecastRunORM:
        """Persist an immutable failed capture record for operational auditability."""
        captured_at = captured_at_utc or datetime.now(timezone.utc)
        if captured_at.tzinfo is None:
            captured_at = captured_at.replace(tzinfo=timezone.utc)
        else:
            captured_at = captured_at.astimezone(timezone.utc)

        tz_name = location.timezone or "Asia/Kolkata"
        run = ForecastRunORM(
            batch_id=batch_id,
            location_id=location.id,
            provider=provider,
            blending_method=blending_method,
            captured_at_utc=captured_at,
            run_local_date=compute_run_local_date(captured_at, tz_name),
            timezone=tz_name,
            forecast_days=forecast_days,
            status="failed",
            error_message=error_message,
        )
        self._session.add(run)
        await self._session.commit()
        await self._session.refresh(run)
        return run

    async def list_locations_with_stats(self) -> list[tuple[LocationORM, int, datetime | None]]:
        """List all locations paired with total captured run count and latest capture time."""
        stmt = (
            select(
                LocationORM,
                func.count(ForecastRunORM.id).label("total_runs"),
                func.max(ForecastRunORM.captured_at_utc).label("latest_captured_at_utc"),
            )
            .outerjoin(ForecastRunORM, ForecastRunORM.location_id == LocationORM.id)
            .group_by(LocationORM.id)
            .order_by(LocationORM.id.asc())
        )
        result = await self._session.execute(stmt)
        return [(row[0], int(row[1]), row[2]) for row in result.all()]

    async def list_runs(
        self,
        *,
        station_code: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[tuple[ForecastRunORM, LocationORM]], int]:
        """List captured forecast runs newest first, optionally filtered by station code."""
        base_filter = []
        if station_code is not None:
            base_filter.append(LocationORM.station_code == station_code.strip().upper())

        count_stmt = (
            select(func.count(ForecastRunORM.id))
            .join(LocationORM, ForecastRunORM.location_id == LocationORM.id)
            .where(*base_filter)
        )
        total = int((await self._session.execute(count_stmt)).scalar_one())

        rows_stmt = (
            select(ForecastRunORM, LocationORM)
            .join(LocationORM, ForecastRunORM.location_id == LocationORM.id)
            .where(*base_filter)
            .order_by(ForecastRunORM.captured_at_utc.desc(), ForecastRunORM.id.desc())
            .limit(limit)
            .offset(offset)
        )
        rows = [(row[0], row[1]) for row in (await self._session.execute(rows_stmt)).all()]
        return rows, total

    async def get_run_detail(
        self,
        run_id: int,
    ) -> tuple[
        ForecastRunORM,
        LocationORM,
        list[ModelPredictionORM],
        list[BlendedForecastORM],
        list[RunModelWeightORM],
    ] | None:
        """Load a complete forecast run and all child predictions, blended outputs, and weights."""
        run_result = await self._session.execute(
            select(ForecastRunORM, LocationORM)
            .join(LocationORM, ForecastRunORM.location_id == LocationORM.id)
            .where(ForecastRunORM.id == run_id)
        )
        pair = run_result.first()
        if pair is None:
            return None

        run, location = pair[0], pair[1]

        preds_result = await self._session.execute(
            select(ModelPredictionORM)
            .where(ModelPredictionORM.run_id == run.id)
            .order_by(
                ModelPredictionORM.variable_id.asc(),
                ModelPredictionORM.model_id.asc(),
                ModelPredictionORM.valid_date.asc(),
            )
        )
        blended_result = await self._session.execute(
            select(BlendedForecastORM)
            .where(BlendedForecastORM.run_id == run.id)
            .order_by(
                BlendedForecastORM.variable_id.asc(),
                BlendedForecastORM.valid_date.asc(),
            )
        )
        weights_result = await self._session.execute(
            select(RunModelWeightORM)
            .where(RunModelWeightORM.run_id == run.id)
            .order_by(
                RunModelWeightORM.variable_id.asc(),
                RunModelWeightORM.model_id.asc(),
            )
        )

        return (
            run,
            location,
            list(preds_result.scalars().all()),
            list(blended_result.scalars().all()),
            list(weights_result.scalars().all()),
        )
