import argparse
import asyncio
from dataclasses import dataclass
from datetime import date, timedelta
import sys
import uuid

import httpx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    MeridianBackendError,
    UpstreamServiceError,
    UpstreamTimeoutError,
)
from app.data.database import get_default_engine, get_default_session_factory
from app.data.repository import ForecastHistoryRepository
from app.services.previous_runs_service import (
    PreviousRunsService,
    reconstruct_runs_from_daily_cells,
)

_MAX_CHUNK_DAYS = 31
_POLITE_DELAY_SECONDS = 0.75
_MAX_RETRY_ATTEMPTS = 5
_BASE_RETRY_DELAY_SECONDS = 2.0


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
    runs_updated: int = 0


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


def _is_retryable_upstream_error(exc: MeridianBackendError) -> bool:
    if isinstance(exc, UpstreamTimeoutError):
        return True
    if isinstance(exc, UpstreamServiceError):
        msg = str(exc)
        return any(
            token in msg
            for token in ("HTTP 429", "HTTP 502", "HTTP 503", "HTTP 504", "request failed")
        )
    return False


async def _fetch_chunk_with_retry(
    service: PreviousRunsService,
    *,
    latitude: float,
    longitude: float,
    chunk_start: date,
    chunk_end: date,
    timezone_name: str,
    max_lead: int,
    base_retry_delay_seconds: float,
) -> tuple[float | None, str, dict[tuple[date, int, str, str], float | None]]:
    for attempt in range(_MAX_RETRY_ATTEMPTS):
        try:
            return await service.fetch_hourly_aggregated_cells(
                latitude=latitude,
                longitude=longitude,
                start_date=chunk_start,
                end_date=chunk_end,
                timezone_name=timezone_name,
                max_lead=max_lead,
            )
        except MeridianBackendError as exc:
            if not _is_retryable_upstream_error(exc) or attempt == _MAX_RETRY_ATTEMPTS - 1:
                raise
            delay = base_retry_delay_seconds * (2**attempt)
            if delay > 0:
                await asyncio.sleep(delay)

    raise AssertionError("Unreachable retry loop termination")


async def backfill_previous_runs(
    *,
    start_date: date,
    end_date: date,
    station_code: str | None = None,
    max_lead: int = 6,
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    verbose: bool = False,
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
    client = http_client or httpx.AsyncClient(timeout=max(cfg.http_timeout_seconds, 45.0))
    service = PreviousRunsService(client=client, settings=cfg)
    polite_delay = _POLITE_DELAY_SECONDS if owns_client else 0.0
    retry_base_delay = _BASE_RETRY_DELAY_SECONDS if owns_client else 0.0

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

                for chunk_idx, (chunk_start, chunk_end) in enumerate(chunks, start=1):
                    if request_counter > 0 and polite_delay > 0:
                        await asyncio.sleep(polite_delay)
                    request_counter += 1

                    if verbose:
                        print(
                            f"[{location.station_code or location.name}] chunk {chunk_idx}/{len(chunks)}: "
                            f"{chunk_start.isoformat()}..{chunk_end.isoformat()}",
                            file=sys.stderr,
                            flush=True,
                        )

                    try:
                        elev, tz_name, chunk_cells = await _fetch_chunk_with_retry(
                            service,
                            latitude=location.latitude,
                            longitude=location.longitude,
                            chunk_start=chunk_start,
                            chunk_end=chunk_end,
                            timezone_name=location.timezone,
                            max_lead=max_lead,
                            base_retry_delay_seconds=retry_base_delay,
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
                            runs_updated=0,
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
                existing_runs = await repo.get_existing_run_dates_map(location.id, provider)

                inserted = 0
                updated = 0
                skipped = 0
                prediction_rows = 0
                for item in reconstructed_runs:
                    incoming_dates = {date.fromisoformat(d) for d in item.forecast.dates}
                    per_day_pred_count = sum(
                        len(var_forecast.models)
                        for var_forecast in item.forecast.variables.values()
                    )

                    existing_entry = existing_runs.get(item.run_local_date)
                    if existing_entry is None:
                        saved_run = await repo.save_forecast_snapshot(
                            location=location,
                            forecast=item.forecast,
                            batch_id=batch_id,
                            provider=provider,
                        )
                        existing_runs[item.run_local_date] = (saved_run.id, set(incoming_dates))
                        inserted += 1
                        prediction_rows += len(incoming_dates) * per_day_pred_count
                        continue

                    existing_run_id, existing_dates = existing_entry
                    missing_dates = incoming_dates - existing_dates
                    if not missing_dates:
                        skipped += 1
                        continue

                    await repo.merge_forecast_snapshot(
                        run_id=existing_run_id,
                        forecast=item.forecast,
                        batch_id=batch_id,
                    )
                    existing_runs[item.run_local_date] = (
                        existing_run_id,
                        existing_dates | incoming_dates,
                    )
                    updated += 1
                    prediction_rows += len(missing_dates) * per_day_pred_count

                outcomes.append(
                    BackfillOutcome(
                        station_code=location.station_code,
                        city=location.name,
                        status="succeeded",
                        runs_inserted=inserted,
                        runs_skipped=skipped,
                        runs_updated=updated,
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
            verbose=True,
        )
    except (ValueError, LookupError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, ValueError) else 1
    finally:
        await get_default_engine().dispose()

    print(f"Backfill batch: {batch_id}")
    print(
        f"{'STN':<5} {'CITY':<14} {'STATUS':<10} "
        f"{'INSERTED':<9} {'UPDATED':<8} {'SKIPPED':<8} {'PRED_ROWS':<10} NOTE"
    )
    for item in outcomes:
        print(
            f"{(item.station_code or '-'):<5} {item.city:<14} {item.status:<10} "
            f"{item.runs_inserted:<9} {item.runs_updated:<8} {item.runs_skipped:<8} "
            f"{item.prediction_rows:<10} {item.note}"
        )

    failures = sum(1 for item in outcomes if item.status != "succeeded")
    return 1 if failures == len(outcomes) else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
