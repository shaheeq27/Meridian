from collections.abc import AsyncIterator, Awaitable
from functools import lru_cache
import inspect
from typing import TypeVar

from fastapi import HTTPException, Request, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import get_settings

_T = TypeVar("_T")


def create_async_engine_from_url(database_url: str) -> AsyncEngine:
    """Create an async SQLAlchemy engine configured for PostgreSQL via asyncpg."""
    return create_async_engine(database_url, pool_pre_ping=True)


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an async session factory bound to the given engine."""
    return async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False)


@lru_cache(maxsize=1)
def get_default_engine() -> AsyncEngine:
    """Return a lazily cached default async engine for CLI scripts or fallback usage."""
    return create_async_engine_from_url(get_settings().database_url)


def get_default_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return a session factory bound to the default engine."""
    return create_session_factory(get_default_engine())


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Yield an AsyncSession per request, overridable via FastAPI dependency overrides."""
    session_factory: async_sessionmaker[AsyncSession] | None = getattr(
        request.app.state, "db_session_factory", None
    )
    if session_factory is None:
        session_factory = get_default_session_factory()

    async with session_factory() as session:
        yield session


async def get_optional_db_session(request: Request) -> AsyncIterator[AsyncSession | None]:
    """Yield a DB session when configured and reachable, or None when unavailable."""
    override = request.app.dependency_overrides.get(get_db_session)
    if override is not None:
        sig = inspect.signature(override)
        result = override(request) if len(sig.parameters) >= 1 else override()
        if inspect.isasyncgen(result):
            try:
                session = await result.__anext__()
            except (SQLAlchemyError, OSError, TimeoutError, StopAsyncIteration):
                yield None
                return
            try:
                yield session
            finally:
                await result.aclose()
            return
        if inspect.isawaitable(result):
            try:
                yield await result
            except (SQLAlchemyError, OSError, TimeoutError):
                yield None
            return
        yield result
        return

    session_factory: async_sessionmaker[AsyncSession] | None = getattr(
        request.app.state, "db_session_factory", None
    )
    if session_factory is None:
        yield None
        return

    try:
        async with session_factory() as session:
            yield session
    except (SQLAlchemyError, OSError, TimeoutError):
        yield None


async def execute_db_query(call: Awaitable[_T]) -> _T:
    """Execute a database coroutine and translate connectivity errors to HTTP 503."""
    try:
        return await call
    except (SQLAlchemyError, OSError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Historical storage database is unavailable.",
        ) from exc
