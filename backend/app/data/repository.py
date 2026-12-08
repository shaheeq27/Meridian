from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import BLENDING_METHOD, MODEL_PRIORS, WEATHER_PROVIDER
from app.data.db_models import (
    BlendedForecastORM,
    ForecastRunORM,
    LocationORM,
    ModelPredictionORM,
    RunModelWeightORM,
)
from app.models.weather import ForecastResponse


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
        lead_times = [(valid_d - run_local_date).days for valid_d in valid_dates]

        prediction_rows: list[ModelPredictionORM] = []
        blended_rows: list[BlendedForecastORM] = []
        weight_rows: list[RunModelWeightORM] = []

        for var_id, var_forecast in forecast.variables.items():
            for model_id, series in var_forecast.models.items():
                weight_rows.append(
                    RunModelWeightORM(
                        run_id=run.id,
                        variable_id=var_id,
                        model_id=model_id,
                        prior_weight=model_priors[model_id],
                        assigned_weight=var_forecast.weights[model_id],
                    )
                )
                for day_idx, predicted_value in enumerate(series):
                    prediction_rows.append(
                        ModelPredictionORM(
                            run_id=run.id,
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
                        run_id=run.id,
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
