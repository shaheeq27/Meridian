import argparse
import asyncio
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import sys
from zoneinfo import ZoneInfo

import httpx

from app.core.config import Settings, get_settings
from app.core.exceptions import MeridianBackendError
from app.data.database import get_default_engine, get_default_session_factory
from app.data.observation_repository import ObservationRepository
from app.data.repository import ForecastHistoryRepository
from app.services.observation_service import ObservationService

_POLITE_DELAY_SECONDS = 0.25


@dataclass(frozen=True, slots=True)
class ObservationIngestOutcome:
    """Summary row for one benchmark city's observation backfill."""

    station_code: str | None
    city: str
    status: str
    date_range: str
    rows_upserted: int
    non_null_rows: int
    source: str
    note: str = ""


def resolve_observation_window(
    settings: Settings,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
) -> tuple[date, date]:
    """Resolve backfill window using IST calendar date and reanalysis lag defaults."""
    today_ist = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    resolved_end = end_date or (today_ist - timedelta(days=settings.observation_reanalysis_lag_days))
    resolved_start = start_date or (resolved_end - timedelta(days=30))
    if resolved_start > resolved_end:
        raise ValueError(
            f"Start date ({resolved_start.isoformat()}) must not be after end date ({resolved_end.isoformat()})."
        )
    return resolved_start, resolved_end


async def ingest_observations(
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    station_code: str | None = None,
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> tuple[date, date, list[ObservationIngestOutcome]]:
    """Backfill ERA5 reanalysis observations for active benchmark locations."""
    cfg = settings or get_settings()
    resolved_start, resolved_end = resolve_observation_window(
        cfg,
        start_date=start_date,
        end_date=end_date,
    )

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=cfg.http_timeout_seconds)
    obs_service = ObservationService(client=client, settings=cfg)

    outcomes: list[ObservationIngestOutcome] = []
    try:
        session_factory = get_default_session_factory()
        async with session_factory() as session:
            history_repo = ForecastHistoryRepository(session)
            obs_repo = ObservationRepository(session)
            locations = await history_repo.list_benchmark_locations(
                active_only=True,
                station_code=station_code,
            )
            if not locations:
                raise LookupError(
                    f"No active benchmark locations found"
                    f"{f' for station {station_code!r}' if station_code else ''}."
                )

            for idx, location in enumerate(locations):
                if idx > 0:
                    await asyncio.sleep(_POLITE_DELAY_SECONDS)

                try:
                    batch = await obs_service.fetch_daily_observations(
                        latitude=location.latitude,
                        longitude=location.longitude,
                        start_date=resolved_start,
                        end_date=resolved_end,
                        timezone=location.timezone,
                    )
                    upserted = await obs_repo.upsert_observations(
                        location_id=location.id,
                        source=batch.source,
                        records=batch.records,
                        ingested_at_utc=datetime.now(timezone.utc),
                    )
                    non_null_count = sum(1 for rec in batch.records if rec.observed_value is not None)
                    outcomes.append(
                        ObservationIngestOutcome(
                            station_code=location.station_code,
                            city=location.name,
                            status="succeeded",
                            date_range=f"{batch.dates[0]}..{batch.dates[-1]}",
                            rows_upserted=upserted,
                            non_null_rows=non_null_count,
                            source=batch.source,
                        )
                    )
                except MeridianBackendError as exc:
                    await session.rollback()
                    outcomes.append(
                        ObservationIngestOutcome(
                            station_code=location.station_code,
                            city=location.name,
                            status="failed",
                            date_range=f"{resolved_start}..{resolved_end}",
                            rows_upserted=0,
                            non_null_rows=0,
                            source=cfg.default_observation_source,
                            note=str(exc),
                        )
                    )
    finally:
        if owns_client:
            await client.aclose()

    return resolved_start, resolved_end, outcomes


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backfill daily ERA5 reanalysis observations for Meridian benchmark cities."
    )
    parser.add_argument(
        "--start",
        type=date.fromisoformat,
        default=None,
        help="Start date (YYYY-MM-DD). Defaults to 30 days before --end.",
    )
    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        default=None,
        help="End date (YYYY-MM-DD). Defaults to today IST minus reanalysis lag days.",
    )
    parser.add_argument(
        "--station",
        type=str,
        default=None,
        help="Optional station code filter (e.g. GAU, BOM, MAA, DEL, BBI).",
    )
    return parser.parse_args()


async def _main() -> int:
    args = _parse_args()
    try:
        start_d, end_d, outcomes = await ingest_observations(
            start_date=args.start,
            end_date=args.end,
            station_code=args.station,
        )
    except (ValueError, LookupError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, ValueError) else 1
    finally:
        await get_default_engine().dispose()

    print(f"Observation window: {start_d.isoformat()} .. {end_d.isoformat()}")
    print(f"{'STN':<5} {'CITY':<14} {'STATUS':<10} {'ROWS':<6} {'NON_NULL':<9} {'SOURCE':<27} NOTE")
    for item in outcomes:
        print(
            f"{(item.station_code or '-'):<5} {item.city:<14} {item.status:<10} "
            f"{item.rows_upserted:<6} {item.non_null_rows:<9} {item.source:<27} "
            f"{item.note or item.date_range}"
        )

    failures = sum(1 for item in outcomes if item.status != "succeeded")
    return 1 if failures == len(outcomes) else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
