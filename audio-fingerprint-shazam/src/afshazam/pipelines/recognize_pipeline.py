"""Recognition pipeline: audio input → RecognitionOutput.

Wraps the fingerprinter + matcher so callers (API, CLI, demo) never wire
the stages together manually.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from ..audio.loader import load_audio, load_audio_bytes
from ..audio.microphone import record as record_microphone
from ..config import get_settings
from ..database.repository import FingerprintRepository
from ..fingerprint.fingerprinter import fingerprint_samples
from ..matching.matcher import Matcher, RecognitionOutput

if TYPE_CHECKING:
    from numpy import ndarray

logger = logging.getLogger(__name__)


def recognize_samples(
    samples: ndarray,
    sample_rate: int | None = None,
    matcher: Matcher | None = None,
    *,
    top_k: int = 3,
    tolerance: int | None = None,
    min_confidence: float | None = None,
) -> RecognitionOutput:
    """Recognize raw mono samples (the core path everything else funnels into)."""
    settings = get_settings()
    matcher = matcher or Matcher(FingerprintRepository())
    result = fingerprint_samples(samples, sample_rate or settings.sample_rate)
    return matcher.match(
        result.hashes,
        result.duration_seconds,
        top_k=top_k,
        tolerance=tolerance,
        min_confidence=min_confidence,
    )


def recognize_file(path: str | Path, matcher: Matcher | None = None) -> RecognitionOutput:
    """Recognize an audio file."""
    settings = get_settings()
    audio = load_audio(path, settings.sample_rate)
    logger.info("Recognizing %s (%.1fs)", Path(path).name, audio.duration_seconds)
    return recognize_samples(audio.samples, settings.sample_rate, matcher)


def recognize_bytes(
    raw: bytes,
    matcher: Matcher | None = None,
    *,
    top_k: int = 3,
) -> RecognitionOutput:
    """Recognize an in-memory audio payload (API upload path)."""
    settings = get_settings()
    audio = load_audio_bytes(raw, settings.sample_rate)
    return recognize_samples(audio.samples, settings.sample_rate, matcher, top_k=top_k)


def recognize_microphone(seconds: float = 5.0, matcher: Matcher | None = None) -> RecognitionOutput:
    """Record from the default microphone and recognize the snippet.

    Raises:
        ImportError: If ``sounddevice`` is not installed.
    """
    settings = get_settings()
    samples = record_microphone(seconds, settings.sample_rate)
    if samples.size == 0:
        return RecognitionOutput(matches=[], query_hashes=0, matched_hashes=0, duration_seconds=0.0)
    return recognize_samples(samples, settings.sample_rate, matcher)


__all__ = ["recognize_bytes", "recognize_file", "recognize_microphone", "recognize_samples"]
