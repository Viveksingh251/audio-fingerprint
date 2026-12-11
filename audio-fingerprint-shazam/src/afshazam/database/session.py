"""Engine and session factory for the configured DATABASE_URL.

Supports both SQLite (zero-setup local demos, tuned with WAL mode, foreign
keys, and memory-mapped temp storage) and PostgreSQL (production libraries
with connection pooling and pre-ping).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.orm import Session, sessionmaker

from ..config import get_settings
from .models import Base

logger = logging.getLogger(__name__)

_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def _configure_sqlite_connection(dbapi_conn: Any, is_memory: bool) -> None:
    """Apply SQLite PRAGMAs for foreign-key cascades and fast bulk I/O."""
    cursor = dbapi_conn.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys = ON")
        cursor.execute("PRAGMA synchronous = NORMAL")
        cursor.execute("PRAGMA temp_store = MEMORY")
        cursor.execute("PRAGMA cache_size = -64000")
        if not is_memory:
            cursor.execute("PRAGMA journal_mode = WAL")
    finally:
        cursor.close()


def _ensure_sqlite_parent_dir(database_url: str) -> bool:
    """Create the parent folder for file-backed SQLite URLs; return ``is_memory``."""
    parsed = make_url(database_url)
    db_path = parsed.database
    if not db_path or db_path == ":memory:":
        return True
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    return False


def get_engine() -> Engine:
    """Return the process-wide engine, creating it on first use."""
    global _engine, _session_factory
    if _engine is None:
        settings = get_settings()
        url = settings.effective_database_url
        is_sqlite = url.startswith("sqlite")
        if is_sqlite:
            is_memory = _ensure_sqlite_parent_dir(url)
            engine = create_engine(
                url,
                connect_args={"check_same_thread": False},
                future=True,
            )

            @event.listens_for(engine, "connect")
            def _on_connect(dbapi_conn: Any, _connection_record: Any) -> None:
                _configure_sqlite_connection(dbapi_conn, is_memory=is_memory)

            _engine = engine
        else:
            _engine = create_engine(
                url,
                pool_pre_ping=True,
                pool_size=10,
                max_overflow=20,
                future=True,
            )

        _session_factory = sessionmaker(bind=_engine, expire_on_commit=False, future=True)
        logger.info("Connected to database", extra={"backend": url.split("://")[0]})
    return _engine


def backend_name() -> str:
    """Return the active dialect name (e.g. ``'sqlite'`` or ``'postgresql'``)."""
    return get_engine().dialect.name


@contextmanager
def session_scope() -> Iterator[Session]:
    """Provide a transactional session; commits on success, rolls back on error."""
    get_engine()
    assert _session_factory is not None
    session = _session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def create_all() -> None:
    """Create all tables (idempotent). Use Alembic for schema migrations."""
    Base.metadata.create_all(get_engine())


def dispose() -> None:
    """Dispose the engine (for tests / graceful shutdown)."""
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
        _engine = None
        _session_factory = None


__all__ = ["backend_name", "create_all", "dispose", "get_engine", "session_scope"]
