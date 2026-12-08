import asyncio
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
import math

import asyncpg
import numpy as np
from sqlalchemy import and_, extract, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.data.db_models import DailyObservationORM, LocationORM
from app.data.seed_locations import BENCHMARK_LOCATIONS, BenchmarkLocationSpec
from app.forecasting.metrics import IMDSeason, get_imd_season
from app.models.observations import ObservationRecord

_EARTH_RADIUS_KM = 6371.0
_SEASON_MONTHS: dict[IMDSeason, tuple[int, ...]] = {
    "Winter": (1, 2),
    "Pre-monsoon": (3, 4, 5),
    "Monsoon": (6, 7, 8, 9),
    "Post-monsoon": (10, 11, 12),
}


@dataclass(frozen=True, slots=True)
class SeasonalReferenceStats:
    """2026 ERA5 seasonal baseline statistics computed from stored daily observations."""

    variable_id: str
    station_code: str
    station_name: str
    distance_km: float
    season: IMDSeason
    mean: float
    std: float
    p90: float
    sample_count: int
    source: str = "open_meteo_era5_reanalysis_2026"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance between two coordinates in kilometers."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return _EARTH_RADIUS_KM * c


def find_nearest_benchmark_station(
    latitude: float,
    longitude: float,
    *,
    max_distance_km: float = 100.0,
) -> tuple[BenchmarkLocationSpec, float] | None:
    """Return nearest Indian benchmark city within `max_distance_km` (Haversine), or None."""
    best_spec: BenchmarkLocationSpec | None = None
    best_dist = float("inf")
    for spec in BENCHMARK_LOCATIONS:
        dist = haversine_km(latitude, longitude, spec.latitude, spec.longitude)
        if dist < best_dist:
            best_dist = dist
            best_spec = spec
    if best_spec is not None and best_dist <= max_distance_km:
        return best_spec, best_dist
    return None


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

    async def get_seasonal_baseline(
        self,
        *,
        latitude: float,
        longitude: float,
        target_date: date,
        max_distance_km: float = 100.0,
        observation_source: str = "open_meteo_era5_reanalysis",
    ) -> dict[str, SeasonalReferenceStats] | None:
        """Compute 2026 seasonal ERA5 reference stats for the nearest benchmark station <= 100 km."""
        nearest = find_nearest_benchmark_station(
            latitude,
            longitude,
            max_distance_km=max_distance_km,
        )
        if nearest is None:
            return None

        station_spec, dist_km = nearest
        season = get_imd_season(target_date)
        season_months = _SEASON_MONTHS[season]

        stmt = (
            select(DailyObservationORM.variable_id, DailyObservationORM.observed_value)
            .join(LocationORM, DailyObservationORM.location_id == LocationORM.id)
            .where(
                LocationORM.station_code == station_spec.station_code,
                DailyObservationORM.source == observation_source,
                DailyObservationORM.observed_value.is_not(None),
                DailyObservationORM.valid_date >= date(2026, 1, 1),
                DailyObservationORM.valid_date <= date(2026, 12, 31),
                extract("month", DailyObservationORM.valid_date).in_(season_months),
            )
        )
        result = await self._session.execute(stmt)

        values_by_var: dict[str, list[float]] = defaultdict(list)
        for var_id, obs_val in result.all():
            if obs_val is not None:
                values_by_var[str(var_id)].append(float(obs_val))

        if not values_by_var:
            return None

        stats_by_var: dict[str, SeasonalReferenceStats] = {}
        for var_id, vals in values_by_var.items():
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            stats_by_var[var_id] = SeasonalReferenceStats(
                variable_id=var_id,
                station_code=station_spec.station_code,
                station_name=station_spec.name,
                distance_km=round(dist_km, 2),
                season=season,
                mean=float(np.mean(arr)),
                std=float(np.std(arr, ddof=0)),
                p90=float(np.percentile(arr, 90)),
                sample_count=int(arr.size),
                source="open_meteo_era5_reanalysis_2026",
            )
        return stats_by_var or None


async def fetch_optional_seasonal_baseline(
    session: AsyncSession | None,
    *,
    latitude: float,
    longitude: float,
    target_date: date,
    max_distance_km: float = 100.0,
    observation_source: str = "open_meteo_era5_reanalysis",
    timeout_seconds: float = 1.5,
) -> dict[str, SeasonalReferenceStats] | None:
    """Safely fetch optional 2026 seasonal baseline stats, returning None if DB is unreachable."""
    if session is None:
        return None
    if find_nearest_benchmark_station(latitude, longitude, max_distance_km=max_distance_km) is None:
        return None

    repo = ObservationRepository(session)
    try:
        return await asyncio.wait_for(
            repo.get_seasonal_baseline(
                latitude=latitude,
                longitude=longitude,
                target_date=target_date,
                max_distance_km=max_distance_km,
                observation_source=observation_source,
            ),
            timeout=timeout_seconds,
        )
    except (SQLAlchemyError, asyncpg.PostgresError, OSError, TimeoutError):
        return None
