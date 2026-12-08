from datetime import date, datetime, timezone

from sqlalchemy import and_, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.data.db_models import DailyObservationORM, LocationORM
from app.models.observations import ObservationRecord


class ObservationRepository:
    """Async PostgreSQL repository for idempotent observation upserts and coverage queries."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def upsert_observations(
        self,
        location_id: int,
        source: str,
        records: list[ObservationRecord],
        ingested_at_utc: datetime,
    ) -> int:
        """Idempotently insert or update daily observations via PostgreSQL ON CONFLICT."""
        if not records:
            return 0

        aware_ingested = (
            ingested_at_utc.replace(tzinfo=timezone.utc)
            if ingested_at_utc.tzinfo is None
            else ingested_at_utc.astimezone(timezone.utc)
        )

        # Deduplicate within batch by unique key so a single INSERT ON CONFLICT statement never collides.
        deduped: dict[tuple[date, str], ObservationRecord] = {
            (rec.valid_date, rec.variable_id): rec for rec in records
        }
        rows = [
            {
                "location_id": location_id,
                "valid_date": rec.valid_date,
                "variable_id": rec.variable_id,
                "source": source,
                "observed_value": rec.observed_value,
                "ingested_at_utc": aware_ingested,
            }
            for rec in deduped.values()
        ]

        stmt = pg_insert(DailyObservationORM).values(rows)
        upsert_stmt = stmt.on_conflict_do_update(
            constraint="uq_daily_observations_loc_date_var_source",
            set_={
                "observed_value": stmt.excluded.observed_value,
                "ingested_at_utc": stmt.excluded.ingested_at_utc,
            },
        )
        await self._session.execute(upsert_stmt)
        await self._session.commit()
        return len(rows)

    async def get_observations(
        self,
        station_code: str,
        start_date: date | None = None,
        end_date: date | None = None,
        variable_id: str | None = None,
        source: str | None = None,
    ) -> list[DailyObservationORM]:
        """Query stored daily observations for a station with optional date, variable, and source filters."""
        stmt = (
            select(DailyObservationORM)
            .join(LocationORM, DailyObservationORM.location_id == LocationORM.id)
            .where(LocationORM.station_code == station_code.strip().upper())
        )
        if start_date is not None:
            stmt = stmt.where(DailyObservationORM.valid_date >= start_date)
        if end_date is not None:
            stmt = stmt.where(DailyObservationORM.valid_date <= end_date)
        if variable_id is not None:
            stmt = stmt.where(DailyObservationORM.variable_id == variable_id)
        if source is not None:
            stmt = stmt.where(DailyObservationORM.source == source)

        stmt = stmt.order_by(DailyObservationORM.valid_date.asc(), DailyObservationORM.variable_id.asc())
        result = await self._session.execute(stmt)
        return list(result.scalars().all())

    async def get_coverage_summary(
        self,
        source: str | None = None,
    ) -> list[tuple[LocationORM, date | None, date | None, int, int]]:
        """Return per-benchmark-city observation date bounds, total rows, and non-null counts."""
        join_condition = DailyObservationORM.location_id == LocationORM.id
        if source is not None:
            join_condition = and_(join_condition, DailyObservationORM.source == source)

        stmt = (
            select(
                LocationORM,
                func.min(DailyObservationORM.valid_date).label("min_date"),
                func.max(DailyObservationORM.valid_date).label("max_date"),
                func.count(DailyObservationORM.id).label("total_rows"),
                func.count(DailyObservationORM.observed_value).label("non_null_rows"),
            )
            .outerjoin(DailyObservationORM, join_condition)
            .where(LocationORM.is_benchmark.is_(True))
            .group_by(LocationORM.id)
            .order_by(LocationORM.id.asc())
        )
        result = await self._session.execute(stmt)
        return [
            (row[0], row[1], row[2], int(row[3]), int(row[4]))
            for row in result.all()
        ]
