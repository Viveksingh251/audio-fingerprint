"""Tests for the structured logging setup."""

from __future__ import annotations

import json
import logging

import pytest

from afshazam.logging_setup import JSONFormatter, configure_logging, get_logger


@pytest.fixture()
def logger():
    """A logger with a JSON handler capturing records in a StringIO buffer."""
    import io

    log = get_logger("test")
    log.setLevel(logging.DEBUG)
    log.propagate = False
    for h in list(log.handlers):
        log.removeHandler(h)
    buffer = io.StringIO()
    handler = logging.StreamHandler(buffer)
    handler.setFormatter(JSONFormatter())
    log.addHandler(handler)
    yield log, buffer
    log.removeHandler(handler)


def test_json_output_shape(logger) -> None:
    log, buffer = logger
    log.info("hello", extra={"track_id": 7})
    record = json.loads(buffer.getvalue().strip())
    assert set(record) >= {"timestamp", "level", "logger", "message", "track_id"}
    assert record["level"] == "INFO"
    assert record["track_id"] == 7


def test_json_output_is_one_object_per_record(logger) -> None:
    log, buffer = logger
    log.info("first")
    log.warning("second", extra={"code": 42})
    lines = buffer.getvalue().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["message"] == "first"
    assert json.loads(lines[1])["code"] == 42


def test_non_serializable_extra_falls_back_to_repr(logger) -> None:
    log, buffer = logger
    log.info("obj", extra={"thing": object()})
    parsed = json.loads(buffer.getvalue().strip())
    assert isinstance(parsed["thing"], str)


def test_exception_included(logger) -> None:
    log, buffer = logger
    try:
        raise ValueError("boom")
    except ValueError:
        log.exception("caught")
    parsed = json.loads(buffer.getvalue().strip())
    assert "ValueError: boom" in parsed["exception"]


def test_get_logger_namespaces_under_afshazam() -> None:
    assert get_logger(__name__).name.startswith("afshazam")
    assert get_logger("afshazam.api.routes").name == "afshazam.api.routes"


def test_configure_logging_idempotent() -> None:
    first = configure_logging()
    n_handlers = len(first.handlers)
    second = configure_logging()
    assert first is second
    assert len(second.handlers) == n_handlers  # not duplicated


def test_configure_logging_force_reinstalls() -> None:
    log = configure_logging()
    configure_logging(force=True)
    assert len(log.handlers) == 1
