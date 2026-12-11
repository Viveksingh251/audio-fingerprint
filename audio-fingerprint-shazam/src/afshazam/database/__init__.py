"""Database layer: SQLAlchemy models, engine/session factory, DAO, migrations."""

from __future__ import annotations

from .cache import HashCache
from .migrations import init_db, run_migrations
from .models import Base, Fingerprint, Track, utcnow
from .repository import (
    FingerprintRepository,
    FingerprintStore,
    IndexResult,
    InMemoryFingerprintStore,
    StoredTrack,
)
from .session import backend_name, create_all, dispose, get_engine, session_scope

__all__ = [
    "Base",
    "Fingerprint",
    "FingerprintRepository",
    "FingerprintStore",
    "HashCache",
    "InMemoryFingerprintStore",
    "IndexResult",
    "StoredTrack",
    "Track",
    "backend_name",
    "create_all",
    "dispose",
    "get_engine",
    "init_db",
    "run_migrations",
    "session_scope",
    "utcnow",
]
