import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from app.core.config import get_settings
from app.data.db_models import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _get_database_url() -> str:
    x_args = context.get_x_argument(as_dictionary=True)
    if x_args.get("db") == "test":
        test_url = get_settings().test_database_url
        if not test_url:
            raise RuntimeError("TEST_DATABASE_URL is not configured.")
        return test_url
    configured_url = config.get_main_option("sqlalchemy.url")
    if configured_url:
        return configured_url
    return get_settings().database_url


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    from app.data.database import normalize_asyncpg_url

    url, _ = normalize_asyncpg_url(_get_database_url())
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Create an async Engine and execute migrations inside a sync adapter."""
    from app.data.database import normalize_asyncpg_url

    normalized_url, connect_args = normalize_asyncpg_url(_get_database_url())
    section = dict(config.get_section(config.config_ini_section, {}))
    section["sqlalchemy.url"] = normalized_url

    engine_kwargs: dict[str, object] = {}
    if connect_args:
        engine_kwargs["connect_args"] = connect_args

    connectable = async_engine_from_config(
        section,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
        **engine_kwargs,
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
