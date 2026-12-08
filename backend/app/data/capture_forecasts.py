import argparse
import asyncio
from dataclasses import dataclass
import sys
import uuid

import httpx

from app.core.config import Settings, get_settings
from app.core.exceptions import MeridianBackendError
from app.data.database import get_default_engine, get_default_session_factory
from app.data.repository import ForecastHistoryRepository
from app.services.weather_service import WeatherService


@dataclass(frozen=True, slots=True)
class CaptureOutcome:
    """Summary entry for a single location capture in a batch."""

    station_code: str | None
    city: str
    status: str
    run_id: int
    run_local_date: str
    forecast_days: int
    note: str


async def capture_all_forecasts(
    *,
    station_code: str | None = None,
    forecast_days: int | None = None,
    settings: Settings | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> tuple[str, list[CaptureOutcome]]:
    """Capture immutable multi-model forecast snapshots for active benchmark locations."""
    cfg = settings or get_settings()
    days = forecast_days if forecast_days is not None else cfg.default_forecast_days
    batch_id = str(uuid.uuid4())

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=cfg.http_timeout_seconds)
    weather_service = WeatherService(client=client, settings=cfg)

    outcomes: list[CaptureOutcome] = []
    try:
        session_factory = get_default_session_factory()
        async with session_factory() as session:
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

            for location in locations:
                try:
                    forecast = await weather_service.get_forecast(
                        latitude=location.latitude,
                        longitude=location.longitude,
                        forecast_days=days,
                    )
                    run = await repo.save_forecast_snapshot(
                        location=location,
                        forecast=forecast,
                        batch_id=batch_id,
                    )
                    outcomes.append(
                        CaptureOutcome(
                            station_code=location.station_code,
                            city=location.name,
                            status=run.status,
                            run_id=run.id,
                            run_local_date=run.run_local_date.isoformat(),
                            forecast_days=run.forecast_days,
                            note=f"{forecast.dates[0]}..{forecast.dates[-1]}",
                        )
                    )
                except MeridianBackendError as exc:
                    await session.rollback()
                    failed_run = await repo.record_failed_run(
                        location=location,
                        batch_id=batch_id,
                        error_message=str(exc),
                        forecast_days=days,
                    )
                    outcomes.append(
                        CaptureOutcome(
                            station_code=location.station_code,
                            city=location.name,
                            status=failed_run.status,
                            run_id=failed_run.id,
                            run_local_date=failed_run.run_local_date.isoformat(),
                            forecast_days=failed_run.forecast_days,
                            note=str(exc),
                        )
                    )
    finally:
        if owns_client:
            await client.aclose()

    return batch_id, outcomes


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture immutable multi-model forecast snapshots for Meridian benchmark cities."
    )
    parser.add_argument(
        "--station",
        type=str,
        default=None,
        help="Optional station code filter (e.g. GAU, BOM, MAA, DEL, BBI).",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=None,
        help="Number of forecast days to capture (1..16, defaults to config default_forecast_days).",
    )
    return parser.parse_args()


async def _main() -> int:
    args = _parse_args()
    if args.days is not None and not (1 <= args.days <= 16):
        print("Error: --days must be between 1 and 16.", file=sys.stderr)
        return 2

    try:
        batch_id, outcomes = await capture_all_forecasts(
            station_code=args.station,
            forecast_days=args.days,
        )
    except LookupError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        await get_default_engine().dispose()

    print(f"Capture batch: {batch_id}")
    print(f"{'STN':<5} {'CITY':<14} {'STATUS':<10} {'RUN_ID':<8} {'LOCAL_DATE':<12} {'DAYS':<5} NOTE")
    for item in outcomes:
        print(
            f"{(item.station_code or '-'):<5} {item.city:<14} {item.status:<10} "
            f"{item.run_id:<8} {item.run_local_date:<12} {item.forecast_days:<5} {item.note}"
        )

    failures = sum(1 for item in outcomes if item.status != "succeeded")
    return 1 if failures == len(outcomes) else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
