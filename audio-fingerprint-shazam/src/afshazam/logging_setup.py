"""Structured logging setup.

Configures the root ``afshazam`` logger once per process:

* JSON handler (default) — one object per line with ``timestamp``,
  ``level``, ``logger``, ``message`` and any extra key/value pairs passed
  via ``extra={...}`` or the ``bind(**kw)`` helper. Machine-parseable for
  log shippers (CloudWatch, ELK, Loki).
* Console handler (``LOG_JSON=false`` or ``app_env=dev``) — human-readable
  with timestamps and level names.

Usage::

    from afshazam.logging_setup import configure_logging, get_logger

    configure_logging()            # once, at process start
    log = get_logger(__name__)
    log.info("indexed track", extra={"track_id": 42, "hashes": 9000})
"""

from __future__ import annotations

import contextvars
import json
import logging
import sys
from typing import Any, ClassVar

from .config import get_settings

_LOGGER_NAME = "afshazam"


_request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "afshazam_request_id", default=None,
)


def _record_factory(*args, **kwargs) -> logging.LogRecord:
    """LogRecord factory that injects the ambient request_id when present."""
    record = logging.LogRecord(*args, **kwargs)
    rid = _request_id_var.get()
    if rid:
        record.request_id = rid
    return record


# Install globally at import so every LogRecord (even ones created before
# configure_logging() runs) carries the ambient request id.
logging.setLogRecordFactory(_record_factory)


class JSONFormatter(logging.Formatter):
    """Formatter emitting one JSON object per log record."""

    RESERVED: ClassVar[frozenset[str]] = frozenset({
        "args", "asctime", "created", "exc_info", "exc_text", "filename",
        "funcName", "levelname", "levelno", "lineno", "module", "msecs",
        "message", "msg", "name", "pathname", "process", "processName",
        "relativeCreated", "stack_info", "thread", "threadName", "taskName",
    })

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # Merge user-supplied extras (skip logging internals).
        for key, value in record.__dict__.items():
            if key not in self.RESERVED and key not in payload:
                payload[key] = _safe(value)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def _safe(value: Any) -> Any:
    """Make a value JSON-serializable (fallback to repr)."""
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return repr(value)


class ConsoleFormatter(logging.Formatter):
    """Human-readable formatter for local development."""

    def format(self, record: logging.LogRecord) -> str:
        extras = [
            f"{k}={v!r}" for k, v in record.__dict__.items()
            if k not in JSONFormatter.RESERVED and k not in ("message", "asctime")
        ]
        base = f"{self.formatTime(record, '%H:%M:%S')} {record.levelname:<7} {record.name}: {record.getMessage()}"
        return f"{base}  ({', '.join(extras)})" if extras else base


def configure_logging(level: str | None = None, *, force: bool = False) -> logging.Logger:
    """Configure the ``afshazam`` logger hierarchy.

    Args:
        level: Override the log level; defaults to ``settings.log_level``.
        force: Remove previously-installed handlers (call again safely).

    Returns:
        The configured root ``afshazam`` logger.
    """
    settings = get_settings()
    log = logging.getLogger(_LOGGER_NAME)

    if log.handlers and not force:
        return log  # already configured

    if force:
        for handler in list(log.handlers):
            log.removeHandler(handler)

    log.setLevel(level or settings.log_level.upper())
    log.propagate = False  # don't double-emit through the root logger

    use_json = settings.log_json and settings.app_env != "dev"
    formatter: logging.Formatter = JSONFormatter() if use_json else ConsoleFormatter()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    log.addHandler(handler)

    # Quiet down noisy third-party loggers unless debugging.
    if (level or settings.log_level).upper() != "DEBUG":
        for noisy in ("urllib3", "httpx", "asyncio", "numba", "matplotlib"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    return log


def set_request_id(request_id: str | None) -> contextvars.Token[str | None]:
    """Bind the ambient request id for this async context (log filter reads it)."""
    return _request_id_var.set(request_id)


def get_request_id() -> str | None:
    """Current ambient request id, if any."""
    return _request_id_var.get()


def get_logger(name: str) -> logging.Logger:
    """Get a child logger under the ``afshazam`` hierarchy.

    Passing ``__name__`` yields names like ``afshazam.fingerprint.peaks``
    — they all inherit the structured handlers installed by
    :func:`configure_logging`.
    """
    if not name.startswith(_LOGGER_NAME + ".") and name != _LOGGER_NAME:
        name = f"{_LOGGER_NAME}.{name}"
    return logging.getLogger(name)


__all__ = ["JSONFormatter", "configure_logging", "get_logger"]
