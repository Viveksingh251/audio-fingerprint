"""End-to-end fingerprinter: audio samples → peaks → combinatorial hashes.

Composes the signal and fingerprint subpackages so callers (pipelines,
API, CLI) need a single entry point, while each DSP step stays
individually testable. Supports both:

* **query mode** (``mode="query"``) — generate fingerprints from a short
  recording without modifying the database.
* **indexing mode** (``mode="index"``) — generate deduplicated fingerprints
  tagged with ``song_id`` and optionally persist them to a repository.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..config import get_settings
from ..logging_setup import get_logger
from ..signal.spectrogram import spectrogram
from .hashing import FingerprintMode, Hash, generate_hashes
from .peaks import Peak, find_peaks

logger = get_logger(__name__)

# Shortest audio worth fingerprinting: below this, not even two peaks can
# pair up within the target zone, so recognition is impossible by design.
MIN_QUERY_SECONDS = 0.25


class EmptyFingerprintError(ValueError):
    """Audio could not produce any fingerprints (too short or silent).

    Raised instead of silently returning empty results so callers (API,
    CLI, demo) can tell a user *why* recognition failed.
    """

if TYPE_CHECKING:
    from pathlib import Path

    from ..database.repository import FingerprintStore


@dataclass(frozen=True, slots=True)
class FingerprintResult:
    """Everything worth keeping from a fingerprinting run."""

    hashes: list[Hash]
    peaks: list[Peak]
    spectrogram: np.ndarray  # dB spectrogram (freq_bins, frames)
    sample_rate: int
    song_id: int | None = None
    mode: FingerprintMode = "query"

    @property
    def duration_seconds(self) -> float:
        """Approximate audio duration implied by the spectrogram width."""
        settings = get_settings()
        return self.spectrogram.shape[1] * settings.hop_length / self.sample_rate

    def as_tuples(self) -> list[tuple[int, int, int | None]]:
        """Return fingerprints as ``(hash, time_offset, song_id)`` tuples."""
        return [h.as_tuple() for h in self.hashes]


def fingerprint_samples(
    samples: np.ndarray,
    sample_rate: int | None = None,
    *,
    mode: FingerprintMode = "query",
    song_id: int | None = None,
    repository: FingerprintStore | None = None,
    title: str | None = None,
    fan_value: int | None = None,
    min_time_delta: int | None = None,
    max_time_delta: int | None = None,
    target_zone_size: int | None = None,
    threshold_db: float | None = None,
    neighborhood_size: int | tuple[int, int] | None = None,
) -> FingerprintResult:
    """Fingerprint raw mono samples in either ``"query"`` or ``"index"`` mode.

    Args:
        samples: 1-D float array in ``[-1, 1]``.
        sample_rate: Rate of ``samples`` (default: settings).
        mode: ``"query"`` (default, short recording lookup) or ``"index"``
            (deduplicates hashes and stores them if ``repository`` is given).
        song_id: Track identifier to attach to generated hashes (required in
            ``"index"`` mode unless ``repository`` is supplied to create a track).
        repository: Optional :class:`FingerprintRepository` used to store
            fingerprints when ``mode="index"``.
        title: Optional track title used if ``repository`` creates a new track.
        fan_value: Optional override for max pairs per anchor peak.
        min_time_delta: Optional override for minimum ``Δt`` between paired peaks.
        max_time_delta: Optional override for maximum ``Δt`` between paired peaks.
        target_zone_size: Optional override for target-zone horizon in frames.
        threshold_db: Optional override for peak amplitude threshold.
        neighborhood_size: Optional override for 2-D local-maxima radius.

    Returns:
        :class:`FingerprintResult` with peaks, hashes, spectrogram, and metadata.
    """
    if mode not in ("index", "query"):
        raise ValueError(f"mode must be 'index' or 'query', got {mode!r}")
    if mode == "index" and song_id is None and repository is None:
        raise ValueError("song_id or repository is required when mode='index'.")

    settings = get_settings()
    rate = sample_rate or settings.sample_rate
    samples = np.asarray(samples, dtype=np.float32)

    # ── Input validation: fail fast with actionable messages ────────
    if samples.ndim != 1:
        raise ValueError(
            f"audio samples must be 1-D mono, got shape {samples.shape}; "
            "downmix first (afshazam.audio.loader.to_mono)"
        )
    duration = samples.size / rate
    if samples.size == 0 or duration < MIN_QUERY_SECONDS:
        raise EmptyFingerprintError(
            f"audio is too short to fingerprint: {duration*1000:.0f} ms "
            f"(minimum {MIN_QUERY_SECONDS*1000:.0f} ms at {rate} Hz)"
        )
    if not np.all(np.isfinite(samples)):
        logger.warning("non-finite samples scrubbed before fingerprinting")
        samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    if float(np.max(np.abs(samples))) < 1e-6:
        raise EmptyFingerprintError(
            "audio is silent (all-zero/near-zero samples); nothing to fingerprint"
        )

    s_db, _freqs = spectrogram(samples, rate)
    peaks = find_peaks(s_db, threshold_db=threshold_db, neighborhood_size=neighborhood_size)
    duration = s_db.shape[1] * settings.hop_length / rate

    resolved_song_id = song_id
    if mode == "index" and repository is not None and resolved_song_id is None:
        resolved_song_id = repository.add_track(
            title=title or "Untitled",
            duration_seconds=duration,
        )

    hashes = generate_hashes(
        peaks,
        fan_value=fan_value,
        min_time_delta=min_time_delta,
        max_time_delta=max_time_delta,
        target_zone_size=target_zone_size,
        song_id=resolved_song_id,
        deduplicate=(mode == "index"),
    )

    if mode == "index" and repository is not None and resolved_song_id is not None:
        repository.add_hashes(resolved_song_id, hashes)

    return FingerprintResult(
        hashes=hashes,
        peaks=peaks,
        spectrogram=s_db,
        sample_rate=rate,
        song_id=resolved_song_id,
        mode=mode,
    )


def fingerprint_file(
    path: str | Path,
    sample_rate: int | None = None,
    *,
    mode: FingerprintMode = "query",
    song_id: int | None = None,
    repository: FingerprintStore | None = None,
    title: str | None = None,
    fan_value: int | None = None,
    min_time_delta: int | None = None,
    max_time_delta: int | None = None,
    target_zone_size: int | None = None,
) -> FingerprintResult:
    """Fingerprint an audio file (load → preprocess → peaks → hashes)."""
    from pathlib import Path as _Path

    from ..audio.loader import load_audio  # local import avoids an audio↔fingerprint cycle

    settings = get_settings()
    rate = sample_rate or settings.sample_rate
    audio = load_audio(path, rate)
    return fingerprint_samples(
        audio.samples,
        rate,
        mode=mode,
        song_id=song_id,
        repository=repository,
        title=title or _Path(path).stem,
        fan_value=fan_value,
        min_time_delta=min_time_delta,
        max_time_delta=max_time_delta,
        target_zone_size=target_zone_size,
    )


__all__ = ["FingerprintResult", "fingerprint_file", "fingerprint_samples"]
