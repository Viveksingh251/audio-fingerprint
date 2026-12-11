"""Repository / DAO layer for fingerprint storage and retrieval.

Defines the :class:`FingerprintStore` protocol so the matching engine is
completely decoupled from the underlying storage backend:

* :class:`FingerprintRepository` — SQLAlchemy backend supporting both
  **SQLite** (local demos) and **PostgreSQL** (larger libraries) with
  dialect-aware bulk upserts and covering-index hash lookups.
* :class:`InMemoryFingerprintStore` — pure reverse-index key-value store
  (``hash -> [(track_id, offset), ...]``) for maximum lookup speed in
  in-memory demos and unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, runtime_checkable

from sqlalchemy import delete, func, insert, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from ..config import get_settings
from .models import Fingerprint, Track
from .session import create_all, session_scope

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..fingerprint.hashing import Hash

HashInput: TypeAlias = "Hash | tuple[int, int] | tuple[int, int, int | None]"


@dataclass(frozen=True, slots=True)
class IndexResult:
    """Outcome of indexing one track."""

    track_id: int
    n_hashes: int
    deduplicated: bool  # True if the same file was already indexed


@dataclass(frozen=True, slots=True)
class StoredTrack:
    """Backend-agnostic track metadata record (used by in-memory store)."""

    id: int
    title: str
    artist: str | None = None
    album: str | None = None
    source_path: str | None = None
    file_hash: str | None = None
    duration_seconds: float | None = None

    @property
    def file_path(self) -> str | None:
        return self.source_path

    @property
    def duration(self) -> float | None:
        return self.duration_seconds


@runtime_checkable
class FingerprintStore(Protocol):
    """Abstract DAO interface consumed by pipelines and the matching engine."""

    def add_track(
        self,
        *,
        title: str,
        artist: str | None = None,
        album: str | None = None,
        source_path: str | None = None,
        file_hash: str | None = None,
        duration_seconds: float | None = None,
    ) -> int: ...

    def get_track(self, track_id: int) -> Any | None: ...

    def list_tracks(self, limit: int = 100, offset: int = 0) -> Sequence[Any]: ...

    def find_track_by_file_hash(self, file_hash: str) -> Any | None: ...

    def delete_track(self, track_id: int) -> bool: ...

    def count_hashes_for_track(self, track_id: int) -> int: ...

    def count_tracks(self) -> int: ...

    def add_hashes(
        self,
        track_id: int,
        hashes: Sequence[HashInput],
        *,
        batch_size: int = 10_000,
    ) -> int: ...

    def lookup_hashes(
        self,
        hash_values: Sequence[int],
        *,
        max_candidates: int | None = None,
    ) -> dict[int, list[tuple[int, int]]]: ...

    def wipe(self) -> None: ...


def _extract_hash_rows(
    track_id: int,
    hashes: Sequence[HashInput],
) -> list[dict[str, int]]:
    """Normalize ``Hash`` objects or ``(hash, offset[, song_id])`` tuples."""
    rows: list[dict[str, int]] = []
    for item in hashes:
        if isinstance(item, tuple):
            hash_val = int(item[0])
            offset_val = int(item[1])
        else:
            hash_val = int(item.value)
            offset_val = int(item.anchor_frame)
        rows.append({"hash": hash_val, "track_id": track_id, "offset": offset_val})
    return rows


class FingerprintRepository:
    """SQLAlchemy-backed CRUD + fast lookup store (SQLite and PostgreSQL)."""

    def __init__(self) -> None:
        create_all()  # idempotent; cheap after the first call

    # ── Track management ─────────────────────────────────────────

    def add_track(
        self,
        *,
        title: str,
        artist: str | None = None,
        album: str | None = None,
        source_path: str | None = None,
        file_hash: str | None = None,
        duration_seconds: float | None = None,
    ) -> int:
        """Insert a track row and return its id."""
        with session_scope() as session:
            track = Track(
                title=title,
                artist=artist,
                album=album,
                source_path=source_path,
                file_hash=file_hash,
                duration_seconds=duration_seconds,
            )
            session.add(track)
            session.flush()
            return track.id

    def get_track(self, track_id: int) -> Track | None:
        with session_scope() as session:
            return session.get(Track, track_id)

    def get_tracks_by_ids(self, track_ids: Sequence[int]) -> dict[int, Track]:
        """Fetch metadata for a specific set of track IDs in one query."""
        if not track_ids:
            return {}
        unique_ids = list(dict.fromkeys(int(tid) for tid in track_ids))
        with session_scope() as session:
            rows = session.scalars(select(Track).where(Track.id.in_(unique_ids)))
            return {t.id: t for t in rows}

    def list_tracks(self, limit: int = 100, offset: int = 0) -> list[Track]:
        with session_scope() as session:
            stmt = select(Track).order_by(Track.id).limit(limit).offset(offset)
            return list(session.scalars(stmt))

    def find_track_by_file_hash(self, file_hash: str) -> Track | None:
        """Deduplication hook: find a track previously indexed from the same file."""
        with session_scope() as session:
            return session.scalar(select(Track).where(Track.file_hash == file_hash))

    def delete_track(self, track_id: int) -> bool:
        with session_scope() as session:
            track = session.get(Track, track_id)
            if track is None:
                return False
            session.delete(track)  # fingerprints cascade
            return True

    def count_hashes_for_track(self, track_id: int) -> int:
        with session_scope() as session:
            return int(
                session.scalar(
                    select(func.count())
                    .select_from(Fingerprint)
                    .where(Fingerprint.track_id == track_id)
                )
                or 0
            )

    def count_tracks(self) -> int:
        with session_scope() as session:
            return int(session.scalar(select(func.count()).select_from(Track)) or 0)

    # ── Fingerprint indexing ─────────────────────────────────────

    def add_hashes(
        self,
        track_id: int,
        hashes: Sequence[HashInput],
        *,
        batch_size: int = 10_000,
    ) -> int:
        """Bulk-insert ``(hash, track_id, offset)`` rows, ignoring duplicates.

        Uses dialect-native ``INSERT ... ON CONFLICT DO NOTHING`` on SQLite and
        PostgreSQL so duplicate occurrences within the same track are skipped
        in-engine without raising ``IntegrityError``.

        Args:
            track_id: Owner track ID.
            hashes: Sequence of :class:`Hash` objects or
                ``(hash, time_offset[, song_id])`` tuples.
            batch_size: Max rows per batch (automatically clamped to stay within
                SQLite's bind-parameter limit).

        Returns:
            Number of newly inserted rows.
        """
        if not hashes:
            return 0
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        rows = _extract_hash_rows(track_id, hashes)
        inserted = 0
        with session_scope() as session:
            dialect = session.bind.dialect.name if session.bind is not None else ""
            # 3 bound columns per row: keep SQLite batches <= 300 rows (900 params).
            chunk_size = min(batch_size, 300) if dialect == "sqlite" else min(batch_size, 5_000)

            for start in range(0, len(rows), chunk_size):
                chunk = rows[start : start + chunk_size]
                if dialect == "sqlite":
                    stmt = sqlite_insert(Fingerprint).values(chunk).on_conflict_do_nothing(
                        index_elements=["hash", "track_id", "offset"]
                    )
                    res = session.execute(stmt)
                    inserted += max(int(getattr(res, "rowcount", 0) or 0), 0)
                elif dialect == "postgresql":
                    stmt_pg = pg_insert(Fingerprint).values(chunk).on_conflict_do_nothing(
                        index_elements=["hash", "track_id", "offset"]
                    )
                    res = session.execute(stmt_pg)
                    inserted += max(int(getattr(res, "rowcount", 0) or 0), 0)
                else:
                    session.execute(insert(Fingerprint), chunk)
                    inserted += len(chunk)
        return inserted

    # ── Lookup (matching hot path) ───────────────────────────────

    def lookup_hashes(
        self,
        hash_values: Sequence[int],
        *,
        max_candidates: int | None = None,
    ) -> dict[int, list[tuple[int, int]]]:
        """Retrieve all matching ``(track_id, offset)`` pairs for query hashes.

        Executes chunked ``IN`` queries projected strictly onto the covering
        index ``(hash, track_id, offset)``.

        Args:
            hash_values: Query hash integers (order-insensitive).
            max_candidates: Optional cap on total candidate rows scanned across
                all query hashes (defaults to ``settings.match_max_candidates``).

        Returns:
            Mapping ``hash -> [(track_id, offset), ...]`` for every hash
            present in the database. Missing hashes are omitted.
        """
        settings = get_settings()
        results: dict[int, list[tuple[int, int]]] = {}
        if not hash_values:
            return results

        unique = list(dict.fromkeys(int(h) for h in hash_values))
        cap = settings.match_max_candidates if max_candidates is None else int(max_candidates)
        total_rows = 0

        with session_scope() as session:
            dialect = session.bind.dialect.name if session.bind is not None else ""
            chunk = 900 if dialect == "sqlite" else 5_000
            for start in range(0, len(unique), chunk):
                if cap > 0 and total_rows >= cap:
                    break
                stmt = select(Fingerprint.hash, Fingerprint.track_id, Fingerprint.offset).where(
                    Fingerprint.hash.in_(unique[start : start + chunk])
                )
                for h, track_id, offset in session.execute(stmt):
                    results.setdefault(int(h), []).append((int(track_id), int(offset)))
                    total_rows += 1
                    if cap > 0 and total_rows >= cap:
                        break
        return results

    # ── Maintenance ──────────────────────────────────────────────

    def wipe(self) -> None:
        """Delete all fingerprints and tracks (testing/dev only)."""
        with session_scope() as session:
            session.execute(delete(Fingerprint))
            session.execute(delete(Track))


class InMemoryFingerprintStore:
    """In-memory reverse-index key-value store implementing :class:`FingerprintStore`.

    Stores a direct ``hash -> [(track_id, offset), ...]`` inverted index in
    RAM for sub-millisecond lookups without SQL overhead — useful for fast
    demos, benchmarks, and unit tests.
    """

    def __init__(self) -> None:
        self._next_id = 1
        self._tracks: dict[int, StoredTrack] = {}
        self._index: dict[int, list[tuple[int, int]]] = {}
        self._seen: set[tuple[int, int, int]] = set()
        self._track_hashes: dict[int, set[tuple[int, int]]] = {}

    def add_track(
        self,
        *,
        title: str,
        artist: str | None = None,
        album: str | None = None,
        source_path: str | None = None,
        file_hash: str | None = None,
        duration_seconds: float | None = None,
    ) -> int:
        track_id = self._next_id
        self._next_id += 1
        self._tracks[track_id] = StoredTrack(
            id=track_id,
            title=title,
            artist=artist,
            album=album,
            source_path=source_path,
            file_hash=file_hash,
            duration_seconds=duration_seconds,
        )
        self._track_hashes[track_id] = set()
        return track_id

    def get_track(self, track_id: int) -> StoredTrack | None:
        return self._tracks.get(track_id)

    def get_tracks_by_ids(self, track_ids: Sequence[int]) -> dict[int, StoredTrack]:
        return {tid: self._tracks[tid] for tid in track_ids if tid in self._tracks}

    def list_tracks(self, limit: int = 100, offset: int = 0) -> list[StoredTrack]:
        ordered = [self._tracks[k] for k in sorted(self._tracks)]
        return ordered[offset : offset + limit]

    def find_track_by_file_hash(self, file_hash: str) -> StoredTrack | None:
        for track in self._tracks.values():
            if track.file_hash == file_hash:
                return track
        return None

    def delete_track(self, track_id: int) -> bool:
        if track_id not in self._tracks:
            return False
        del self._tracks[track_id]
        entries = self._track_hashes.pop(track_id, set())
        for h, off in entries:
            self._seen.discard((h, track_id, off))
            bucket = self._index.get(h)
            if bucket is not None:
                filtered = [pair for pair in bucket if pair[0] != track_id]
                if filtered:
                    self._index[h] = filtered
                else:
                    del self._index[h]
        return True

    def count_hashes_for_track(self, track_id: int) -> int:
        return len(self._track_hashes.get(track_id, ()))

    def count_tracks(self) -> int:
        return len(self._tracks)

    def add_hashes(
        self,
        track_id: int,
        hashes: Sequence[HashInput],
        *,
        batch_size: int = 10_000,
    ) -> int:
        _ = batch_size
        if track_id not in self._tracks:
            raise KeyError(f"Unknown track_id: {track_id}")
        if not hashes:
            return 0

        inserted = 0
        track_set = self._track_hashes[track_id]
        for row in _extract_hash_rows(track_id, hashes):
            h = row["hash"]
            off = row["offset"]
            key = (h, track_id, off)
            if key in self._seen:
                continue
            self._seen.add(key)
            track_set.add((h, off))
            self._index.setdefault(h, []).append((track_id, off))
            inserted += 1
        return inserted

    def lookup_hashes(
        self,
        hash_values: Sequence[int],
        *,
        max_candidates: int | None = None,
    ) -> dict[int, list[tuple[int, int]]]:
        if not hash_values:
            return {}
        cap = get_settings().match_max_candidates if max_candidates is None else int(max_candidates)
        results: dict[int, list[tuple[int, int]]] = {}
        total_rows = 0
        for raw_h in dict.fromkeys(int(v) for v in hash_values):
            if cap > 0 and total_rows >= cap:
                break
            hits = self._index.get(raw_h)
            if not hits:
                continue
            if cap > 0 and total_rows + len(hits) > cap:
                take = cap - total_rows
                results[raw_h] = list(hits[:take])
                total_rows += take
                break
            results[raw_h] = list(hits)
            total_rows += len(hits)
        return results

    def wipe(self) -> None:
        self._next_id = 1
        self._tracks.clear()
        self._index.clear()
        self._seen.clear()
        self._track_hashes.clear()


__all__ = [
    "FingerprintRepository",
    "FingerprintStore",
    "HashInput",
    "InMemoryFingerprintStore",
    "IndexResult",
    "StoredTrack",
]
