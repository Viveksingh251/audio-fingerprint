"""Optional Redis-backed cache for the matching hot path.

Enabled when ``settings.redis_enabled`` is true. If Redis is
unreachable, all operations degrade silently to no-ops — matching still
works, just slower.
"""

from __future__ import annotations

import logging
import pickle
from typing import Any

from ..config import get_settings

logger = logging.getLogger(__name__)


class HashCache:
    """Thin cache over ``hash -> [(track_id, offset), ...]`` lookups."""

    def __init__(self) -> None:
        self._client: Any | None = None
        if get_settings().redis_enabled:
            try:
                import redis

                settings = get_settings()
                self._client = redis.Redis.from_url(settings.redis_url, decode_responses=False)
                self._client.ping()
                self._ttl = settings.redis_ttl_seconds
                logger.info("Redis cache connected at %s", settings.redis_url)
            except Exception as exc:  # pragma: no cover - env-dependent
                logger.warning("Redis unavailable (%s); continuing without cache", exc)
                self._client = None

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def get(self, key: str) -> Any | None:
        if self._client is None:
            return None
        try:
            blob = self._client.get(key)
            return pickle.loads(blob) if blob is not None else None
        except Exception as exc:  # pragma: no cover
            logger.debug("Cache read failed: %s", exc)
            return None

    def set(self, key: str, value: Any) -> None:
        if self._client is None:
            return
        try:
            self._client.setex(key, self._ttl, pickle.dumps(value))
        except Exception as exc:  # pragma: no cover
            logger.debug("Cache write failed: %s", exc)

    def get_many_hashes(self, hash_values: list[int]) -> tuple[dict[int, list[tuple[int, int]]], list[int]]:
        """Multi-get for hash lookups.

        Returns:
            ``(found, misses)`` — cached mappings and hashes to query in SQL.
        """
        found: dict[int, list[tuple[int, int]]] = {}
        misses: list[int] = []
        if self._client is None:
            return found, hash_values
        try:
            keys = [f"fp:{h}".encode() for h in hash_values]
            blobs = self._client.mget(keys)
            for h, blob in zip(hash_values, blobs, strict=True):
                if blob is None:
                    misses.append(h)
                else:
                    found[h] = pickle.loads(blob)
            return found, misses
        except Exception as exc:  # pragma: no cover
            logger.debug("Cache mget failed: %s", exc)
            return {}, hash_values

    def store_many_hashes(self, results: dict[int, list[tuple[int, int]]]) -> None:
        """Store the SQL-miss results back into the cache."""
        if self._client is None or not results:
            return
        try:
            mapping = {f"fp:{h}".encode(): pickle.dumps(v) for h, v in results.items()}
            pipe = self._client.pipeline(transaction=False)
            for key, blob in mapping.items():
                pipe.setex(key, self._ttl, blob)
            pipe.execute()
        except Exception as exc:  # pragma: no cover
            logger.debug("Cache mset failed: %s", exc)


__all__ = ["HashCache"]
