"""SQLAlchemy ORM models for the fingerprint database.

Schema is deliberately minimal:

* ``tracks``       — one row per indexed song (metadata only).
* ``fingerprints`` — one row per ``(hash, track, offset)`` occurrence.

SQLite is the default backend; the same models work on PostgreSQL.
For production scale, consider a dedicated column store or Redis hash
tables for ``fingerprints`` (see repository.py).
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    BigInteger,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base for all models."""


def utcnow() -> datetime:
    """Timezone-aware UTC now (DB-agnostic default for timestamps)."""
    return datetime.now(UTC)


class Track(Base):
    """A song indexed into the fingerprint database."""

    __tablename__ = "tracks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    artist: Mapped[str | None] = mapped_column(String(255), nullable=True)
    album: Mapped[str | None] = mapped_column(String(255), nullable=True)
    source_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    file_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)  # sha256 of the file, for dedup
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    fingerprints: Mapped[list[Fingerprint]] = relationship(
        back_populates="track", cascade="all, delete-orphan",
    )

    @property
    def file_path(self) -> str | None:
        """Alias for :attr:`source_path`."""
        return self.source_path

    @property
    def duration(self) -> float | None:
        """Alias for :attr:`duration_seconds`."""
        return self.duration_seconds

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Track id={self.id} {self.artist!r} – {self.title!r}>"


class Fingerprint(Base):
    """A single hash occurrence: hash → (track, time offset).

    Rows are *bulk* inserted during indexing; lookups always filter on
    ``hash`` so the covering index below enables index-only scans on both
    SQLite and PostgreSQL without touching the heap table.
    """

    __tablename__ = "fingerprints"

    # BigInteger PK with an SQLite variant: SQLite only autoincrements INTEGER PKs.
    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    hash: Mapped[int] = mapped_column(BigInteger, nullable=False)  # packed 56-bit hash
    track_id: Mapped[int] = mapped_column(ForeignKey("tracks.id", ondelete="CASCADE"), nullable=False)
    offset: Mapped[int] = mapped_column(Integer, nullable=False)  # anchor frame index in the track

    track: Mapped[Track] = relationship(back_populates="fingerprints")

    @property
    def song_id(self) -> int:
        """Alias for :attr:`track_id`."""
        return self.track_id

    @property
    def time_offset(self) -> int:
        """Alias for :attr:`offset`."""
        return self.offset

    __table_args__ = (
        # Covering index on (hash, track_id, offset) avoids heap lookups on match queries.
        Index("ix_fingerprints_hash", "hash", "track_id", "offset"),
        Index("ix_fingerprints_track", "track_id"),
        UniqueConstraint("hash", "track_id", "offset", name="uq_fingerprint"),
    )

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Fingerprint hash={self.hash} track={self.track_id} offset={self.offset}>"


__all__ = ["Base", "Fingerprint", "Track", "utcnow"]
