"""Database initialization and Alembic migration helpers."""

from __future__ import annotations

from pathlib import Path

from ..config import get_settings
from .session import create_all


def _default_alembic_ini() -> Path | None:
    """Locate ``alembic.ini`` from the package root or current working directory."""
    candidates = [
        Path.cwd() / "alembic.ini",
        Path(__file__).resolve().parents[3] / "alembic.ini",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def run_migrations(
    revision: str = "head",
    *,
    database_url: str | None = None,
    alembic_ini: str | Path | None = None,
) -> None:
    """Run Alembic migrations up to ``revision`` (default ``'head'``)."""
    from alembic.config import Config

    from alembic import command

    ini_path = Path(alembic_ini) if alembic_ini is not None else _default_alembic_ini()
    if ini_path is None or not ini_path.is_file():
        raise FileNotFoundError("Could not locate alembic.ini to run migrations.")

    cfg = Config(str(ini_path))
    cfg.set_main_option("script_location", str(ini_path.parent / "alembic"))
    url = database_url or get_settings().effective_database_url
    cfg.set_main_option("sqlalchemy.url", url)
    command.upgrade(cfg, revision)


def init_db(*, use_migrations: bool = False, database_url: str | None = None) -> None:
    """Initialize the database schema via Alembic or ``Base.metadata.create_all``."""
    if use_migrations:
        run_migrations("head", database_url=database_url)
    else:
        create_all()


__all__ = ["init_db", "run_migrations"]
