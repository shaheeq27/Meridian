import argparse
import asyncio
from dataclasses import dataclass
from datetime import date, timedelta
import sys
import uuid

import httpx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.core.exceptions import MeridianBackendError
from app.data.database import get_default_engine, get_default_session_factory
from app.data.repository import ForecastHistoryRepository
from app.services.previous_runs_service import (
    PreviousRunsService,
    reconstruct_runs_from_daily_cells,
)

_MAX_CHUNK_DAYS = 31
_POLITE_DELAY_SECONDS = 0.35


@dataclass(frozen=True, slots=True)
class BackfillOutcome:
    """Per-city summary for a Previous Model Runs backfill run."""

    station_code: str | None
    city: str
    status: str
    runs_inserted: int
    runs_skipped: int
    prediction_rows: int
    note: str = ""


def iter_date_chunks(start_date: date, end_date: date, max_days: int = _MAX_CHUNK_DAYS) -> list[tuple[date, date]]:
    """Split an inclusive date range into chunks of at most `max_days` calendar days."""
    if start_date > end_date:
        raise ValueError("start_date must not be after end_date.")
    chunks: list[tuple[date, date]] = []
    cur = start_date
    while cur <= end_date:
        chunk_end = min(cur + timedelta(days=max_days - 1), end_date)
        chunks.append((cur, chunk_end))
        cur = chunk_end + timedelta(days=1)
    return chunks


async def backfill_previous_runs(
    *,
    start_date: date,
    end_date: date,
    station_code: str | None = None,
    max_lead: int = 6,
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> tuple[str, list[BackfillOutcome]]:
    """Backfill historical forecast runs from Open-Meteo Previous Runs API into PostgreSQL."""
    if start_date > end_date:
        raise ValueError("start_date must not be after end_date.")
    if not (0 <= max_lead <= 6):
        raise ValueError("max_lead must be between 0 and 6.")

    cfg = settings or get_settings()
    provider = cfg.previous_runs_provider_name
    batch_id = str(uuid.uuid4())
    chunks = iter_date_chunks(start_date, end_date)

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=max(cfg.http_timeout_seconds, 30.0))
    service = PreviousRunsService(client=client, settings=cfg)

    outcomes: list[BackfillOutcome] = []
    try:
        resolved_factory = session_factory or get_default_session_factory()
        async with resolved_factory() as session:
            repo = ForecastHistoryRepository(session)
            locations = await repo.list_benchmark_locations(
                active_only=True,
                station_code=station_code,
            )
            if not locations:
                raise LookupError(
                    f"No active benchmark locations found"
                    f"{f' for station {station_code!r}' if station_code else ''}."
                )

            request_counter = 0
            for location in locations:
                merged_cells: dict[tuple[date, int, str, str], float | None] = {}
                resolved_elevation = location.elevation
                resolved_tz = location.timezone
                failed_note: str | None = None

                for chunk_start, chunk_end in chunks:
                    if request_counter > 0:
                        await asyncio.sleep(_POLITE_DELAY_SECONDS)
                    request_counter += 1

                    try:
                        elev, tz_name, chunk_cells = await service.fetch_hourly_aggregated_cells(
                            latitude=location.latitude,
                            longitude=location.longitude,
                            start_date=chunk_start,
                            end_date=chunk_end,
                            timezone_name=location.timezone,
                            max_lead=max_lead,
                        )
                        if elev is not None:
                            resolved_elevation = elev
                        resolved_tz = tz_name
                        merged_cells.update(chunk_cells)
                    except MeridianBackendError as exc:
                        failed_note = str(exc)
                        break

                if failed_note is not None:
                    await session.rollback()
                    outcomes.append(
                        BackfillOutcome(
                            station_code=location.station_code,
                            city=location.name,
                            status="failed",
                            runs_inserted=0,
                            runs_skipped=0,
                            prediction_rows=0,
                            note=failed_note,
                        )
                    )
                    continue

                reconstructed_runs = reconstruct_runs_from_daily_cells(
                    latitude=location.latitude,
                    longitude=location.longitude,
                    elevation=resolved_elevation,
                    timezone_name=resolved_tz,
                    daily_cells=merged_cells,
                )
                existing_run_dates = await repo.list_succeeded_run_dates(location.id, provider)

                inserted = 0
                skipped = 0
                prediction_rows = 0
                for item in reconstructed_runs:
                    if item.run_local_date in existing_run_dates:
                        skipped += 1
                        continue
                    await repo.save_forecast_snapshot(
                        location=location,
                        forecast=item.forecast,
                        batch_id=batch_id,
                        provider=provider,
                    )
                    existing_run_dates.add(item.run_local_date)
                    inserted += 1
                    prediction_rows += sum(
                        len(series)
                        for var_forecast in item.forecast.variables.values()
                        for series in var_forecast.models.values()
                    )

                outcomes.append(
                    BackfillOutcome(
                        station_code=location.station_code,
                        city=location.name,
                        status="succeeded",
                        runs_inserted=inserted,
                        runs_skipped=skipped,
                        prediction_rows=prediction_rows,
                        note=f"{start_date.isoformat()}..{end_date.isoformat()}",
                    )
                )
    finally:
        if owns_client:
            await client.aclose()

    return batch_id, outcomes


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backfill historical forecast runs from Open-Meteo Previous Model Runs API."
    )
    parser.add_argument("--start", type=date.fromisoformat, required=True, help="Start date (YYYY-MM-DD).")
    parser.add_argument("--end", type=date.fromisoformat, required=True, help="End date (YYYY-MM-DD).")
    parser.add_argument("--station", type=str, default=None, help="Optional station code (e.g. GAU).")
    parser.add_argument("--max-lead", type=int, default=6, help="Maximum lead days 0..6 (default 6).")
    return parser.parse_args()


async def _main() -> int:
    args = _parse_args()
    try:
        batch_id, outcomes = await backfill_previous_runs(
            start_date=args.start,
            end_date=args.end,
            station_code=args.station,
            max_lead=args.max_lead,
        )
    except (ValueError, LookupError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, ValueError) else 1
    finally:
        await get_default_engine().dispose()

    print(f"Backfill batch: {batch_id}")
    print(f"{'STN':<5} {'CITY':<14} {'STATUS':<10} {'INSERTED':<9} {'SKIPPED':<8} {'PRED_ROWS':<10} NOTE")
    for item in outcomes:
        print(
            f"{(item.station_code or '-'):<5} {item.city:<14} {item.status:<10} "
            f"{item.runs_inserted:<9} {item.runs_skipped:<8} {item.prediction_rows:<10} {item.note}"
        )

    failures = sum(1 for item in outcomes if item.status != "succeeded")
    return 1 if failures == len(outcomes) else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
