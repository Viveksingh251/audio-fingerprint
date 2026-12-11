"""Shared FastAPI dependencies (singletons for the heavy objects)."""

from __future__ import annotations

from functools import lru_cache

from ..database.repository import FingerprintRepository
from ..matching.matcher import Matcher


@lru_cache
def get_repository() -> FingerprintRepository:
    """Process-wide repository singleton."""
    return FingerprintRepository()


@lru_cache
def get_matcher() -> Matcher:
    """Process-wide matcher singleton (uses the repository singleton)."""
    return Matcher(get_repository())
