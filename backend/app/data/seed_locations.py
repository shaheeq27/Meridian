import asyncio
from dataclasses import dataclass
from typing import Final

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.data.database import get_default_engine, get_default_session_factory
from app.data.db_models import LocationORM


@dataclass(frozen=True, slots=True)
class BenchmarkLocationSpec:
    """Canonical Indian benchmark city metadata aligned with frontend presets and stations."""

    station_code: str
    name: str
    admin1: str
    country: str
    sub_region: str
    macro_region: str
    latitude: float
    longitude: float
    timezone: str = "Asia/Kolkata"


BENCHMARK_LOCATIONS: Final[tuple[BenchmarkLocationSpec, ...]] = (
    BenchmarkLocationSpec(
        station_code="GAU",
        name="Guwahati",
        admin1="Assam",
        country="India",
        sub_region="Brahmaputra valley",
        macro_region="North-East",
        latitude=26.18,
        longitude=91.75,
    ),
    BenchmarkLocationSpec(
        station_code="BOM",
        name="Mumbai",
        admin1="Maharashtra",
        country="India",
        sub_region="Konkan coast",
        macro_region="West coast",
        latitude=19.07,
        longitude=72.88,
    ),
    BenchmarkLocationSpec(
        station_code="MAA",
        name="Chennai",
        admin1="Tamil Nadu",
        country="India",
        sub_region="Coromandel",
        macro_region="Peninsula",
        latitude=13.08,
        longitude=80.27,
    ),
    BenchmarkLocationSpec(
        station_code="DEL",
        name="New Delhi",
        admin1="Delhi",
        country="India",
        sub_region="Indo-Gangetic plain",
        macro_region="Indo-Gangetic",
        latitude=28.61,
        longitude=77.21,
    ),
    BenchmarkLocationSpec(
        station_code="BBI",
        name="Bhubaneswar",
        admin1="Odisha",
        country="India",
        sub_region="Odisha coast",
        macro_region="East coast",
        latitude=20.30,
        longitude=85.82,
    ),
)


async def seed_benchmark_locations(session: AsyncSession) -> list[LocationORM]:
    """Idempotently insert or update the 5 canonical Indian benchmark locations."""
    codes = [spec.station_code for spec in BENCHMARK_LOCATIONS]
    existing_result = await session.execute(
        select(LocationORM).where(LocationORM.station_code.in_(codes))
    )
    existing_by_code = {
        loc.station_code: loc for loc in existing_result.scalars().all() if loc.station_code
    }

    persisted: list[LocationORM] = []
    for spec in BENCHMARK_LOCATIONS:
        location = existing_by_code.get(spec.station_code)
        if location is None:
            location = LocationORM(
                station_code=spec.station_code,
                name=spec.name,
                admin1=spec.admin1,
                country=spec.country,
                sub_region=spec.sub_region,
                macro_region=spec.macro_region,
                latitude=spec.latitude,
                longitude=spec.longitude,
                timezone=spec.timezone,
                is_benchmark=True,
                is_active=True,
            )
            session.add(location)
        else:
            location.name = spec.name
            location.admin1 = spec.admin1
            location.country = spec.country
            location.sub_region = spec.sub_region
            location.macro_region = spec.macro_region
            location.latitude = spec.latitude
            location.longitude = spec.longitude
            location.timezone = spec.timezone
            location.is_benchmark = True
            location.is_active = True
        persisted.append(location)

    await session.commit()
    for loc in persisted:
        await session.refresh(loc)
    return persisted


async def _main() -> None:
    session_factory = get_default_session_factory()
    async with session_factory() as session:
        locations = await seed_benchmark_locations(session)
        print(f"Seeded {len(locations)} benchmark locations:")
        for loc in locations:
            print(
                f"  - {loc.station_code}: {loc.name}, {loc.admin1} "
                f"({loc.latitude:.2f}, {loc.longitude:.2f}) [{loc.macro_region}]"
            )
    await get_default_engine().dispose()


if __name__ == "__main__":
    asyncio.run(_main())
