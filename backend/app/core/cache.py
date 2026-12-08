from collections import OrderedDict
from collections.abc import Callable, Hashable
import time
from typing import Generic, TypeVar

_K = TypeVar("_K", bound=Hashable)
_V = TypeVar("_V")


class TTLCache(Generic[_K, _V]):
    """Bounded in-memory LRU/TTL cache keyed by hashable tuples."""

    def __init__(
        self,
        *,
        ttl_seconds: float,
        max_entries: int = 256,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_seconds = float(ttl_seconds)
        self._max_entries = int(max_entries)
        self._clock = clock
        self._store: OrderedDict[_K, tuple[float, _V]] = OrderedDict()

    @property
    def enabled(self) -> bool:
        """Return whether caching is active (`ttl_seconds > 0` and `max_entries > 0`)."""
        return self._ttl_seconds > 0.0 and self._max_entries > 0

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, (expires_at, _val) in self._store.items() if now >= expires_at]
        for key in expired:
            del self._store[key]

    def get(self, key: _K) -> _V | None:
        """Retrieve a non-expired cached value and refresh LRU recency, or return None."""
        if not self.enabled:
            return None
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        now = self._clock()
        if now >= expires_at:
            del self._store[key]
            return None
        self._store.move_to_end(key)
        return value

    def set(self, key: _K, value: _V) -> None:
        """Insert or update a cached value with TTL, evicting LRU entries at capacity."""
        if not self.enabled:
            return
        now = self._clock()
        if key in self._store:
            del self._store[key]
        self._evict_expired(now)
        while len(self._store) >= self._max_entries:
            self._store.popitem(last=False)
        self._store[key] = (now + self._ttl_seconds, value)

    def clear(self) -> None:
        """Remove all entries from the cache."""
        self._store.clear()

    def __len__(self) -> int:
        self._evict_expired(self._clock())
        return len(self._store)
