"""Combinatorial peak hashing (the Shazam-style "fan-out" step).

Why combinatorial hashing of peak pairs is used
----------------------------------------------
A single spectrogram peak ``(f, t)`` has too little entropy to identify a
song in a large catalog: thousands of tracks share energy around 440 Hz.
Conversely, hashing an entire audio frame is brittle to noise, EQ, and
compression.

Pairing each **anchor peak** ``(f1, t1)`` with up to ``fan_value`` later
**target peaks** ``(f2, t2)`` inside a bounded target zone ``Δt = t2 - t1``
solves both problems at once (Wang, 2003):

1. **High specificity (combinatorial entropy)** — Packing ``(f1, f2, Δt)``
   into one integer yields ~56 bits of discriminative structure per pair,
   dramatically reducing false hash collisions across large databases.
2. **Time-translation invariance** — Because the hash encodes the *relative*
   delay ``Δt`` rather than absolute timestamps, a short snippet cut from
   anywhere inside a track produces the exact same hashes as the full song.
3. **Noise & distortion resilience** — Even if background noise or lossy
   compression drops some peaks, surviving pairs within the local target
   zone still match and vote coherently at ``offset_song - offset_query``.
4. **Fast O(1) index lookups** — Each hash maps directly to ``(song_id, t1)``
   entries in an inverted index, making recognition linear in query size.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from ..config import get_settings

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .peaks import Peak

# ── Hash packing layout (56 bits, fits in signed 64-bit BIGINT) ───
#   bits [55..36]: f1  (20 bits, up to 1,048,575 bins)
#   bits [35..20]: Δt  (16 bits, up to 65,535 frames)
#   bits [19..0]:  f2  (20 bits, up to 1,048,575 bins)
F1_BITS = 20
DT_BITS = 16
F2_BITS = 20

_F1_MAX = 1 << F1_BITS
_DT_MAX = 1 << DT_BITS
_F2_MAX = 1 << F2_BITS
_F1_SHIFT = F2_BITS + DT_BITS
_DT_SHIFT = F2_BITS
_DT_MASK = _DT_MAX - 1
_F2_MASK = _F2_MAX - 1
_F1_MASK = _F1_MAX - 1

FingerprintMode = Literal["index", "query"]


@dataclass(frozen=True, slots=True)
class Hash:
    """A fingerprint hash together with its anchor time offset and optional song id."""

    value: int                 # packed integer hash of (f1, f2, Δt)
    anchor_frame: int          # absolute time offset (frame index) of the anchor
    song_id: int | None = None  # owning track id (set during indexing, None for queries)

    @property
    def time_offset(self) -> int:
        """Absolute time offset (frame index) of the anchor peak."""
        return self.anchor_frame

    def as_tuple(self) -> tuple[int, int, int | None]:
        """Return ``(hash, time_offset, song_id)``."""
        return (self.value, self.anchor_frame, self.song_id)


def pack_hash(f1: int, f2: int, delta_t: int) -> int:
    """Pack ``(f1, f2, Δt)`` into a single 56-bit unsigned integer.

    Args:
        f1: Anchor peak frequency bin index.
        f2: Target peak frequency bin index.
        delta_t: Time difference ``t_target - t_anchor`` in frames.

    Raises:
        ValueError: If any component is negative or exceeds its bit width.
    """
    if not (0 <= f1 < _F1_MAX):
        raise ValueError(f"f1 out of range: {f1}")
    if not (0 <= f2 < _F2_MAX):
        raise ValueError(f"f2 out of range: {f2}")
    if not (0 <= delta_t < _DT_MAX):
        raise ValueError(f"delta_t out of range: {delta_t}")
    return (f1 << _F1_SHIFT) | (delta_t << _DT_SHIFT) | f2


def unpack_hash(hash_value: int) -> tuple[int, int, int]:
    """Inverse of :func:`pack_hash` — returns ``(f1, delta_t, f2)``."""
    f1 = (hash_value >> _F1_SHIFT) & _F1_MASK
    delta_t = (hash_value >> _DT_SHIFT) & _DT_MASK
    f2 = hash_value & _F2_MASK
    return f1, delta_t, f2


def _normalize_peaks(peaks: Sequence[Peak] | np.ndarray) -> list[tuple[int, int]]:
    """Extract and deterministically sort ``(frame, freq_bin)`` pairs."""
    if isinstance(peaks, np.ndarray):
        if peaks.size == 0:
            return []
        if peaks.ndim != 2 or peaks.shape[1] < 2:
            raise ValueError(
                f"Peak array must have shape (N, 2) or (N, 3), got {peaks.shape}"
            )
        coords = [(int(row[0]), int(row[1])) for row in peaks]
    else:
        coords = [(int(p.frame), int(p.freq_bin)) for p in peaks]

    coords.sort()
    return coords


def generate_hashes(
    peaks: Sequence[Peak] | np.ndarray,
    *,
    fan_value: int | None = None,
    min_time_delta: int | None = None,
    max_time_delta: int | None = None,
    target_zone_size: int | None = None,
    song_id: int | None = None,
    deduplicate: bool = False,
) -> list[Hash]:
    """Generate deterministic combinatorial hashes from spectrogram peaks.

    For each anchor peak ``(t1, f1)``, pairs it with up to ``fan_value`` later
    peaks ``(t2, f2)`` whose time delta ``Δt = t2 - t1`` satisfies
    ``min_time_delta <= Δt <= min(max_time_delta, target_zone_size)``.

    Args:
        peaks: Sequence of :class:`Peak` objects or an ``(N, 3)`` array of
            ``(time_index, frequency_bin, amplitude)`` (sorted automatically).
        fan_value: Maximum number of target peaks paired with each anchor
            (default: ``settings.fan_value``).
        min_time_delta: Minimum allowed ``Δt`` in frames (default:
            ``settings.min_hash_time_delta``).
        max_time_delta: Maximum allowed ``Δt`` in frames (default:
            ``settings.max_hash_time_delta``).
        target_zone_size: Target-zone horizon in frames (default:
            ``settings.target_zone_size``).
        song_id: Optional song/track identifier attached to every generated
            :class:`Hash` (used in indexing mode; ``None`` in query mode).
        deduplicate: If ``True``, drop duplicate ``(hash, anchor_frame)`` pairs
            while keeping identical hashes that occur at different time offsets.

    Returns:
        Deterministic list of :class:`Hash` objects ordered by anchor time.
    """
    settings = get_settings()
    fan = settings.fan_value if fan_value is None else int(fan_value)
    min_dt = settings.min_hash_time_delta if min_time_delta is None else int(min_time_delta)
    max_dt = settings.max_hash_time_delta if max_time_delta is None else int(max_time_delta)
    zone = settings.target_zone_size if target_zone_size is None else int(target_zone_size)

    if fan <= 0:
        raise ValueError(f"fan_value must be positive, got {fan}")
    if min_dt < 0:
        raise ValueError(f"min_time_delta must be non-negative, got {min_dt}")
    if max_dt <= 0 or max_dt < min_dt:
        raise ValueError(
            f"max_time_delta ({max_dt}) must be positive and >= min_time_delta ({min_dt})"
        )
    if zone <= 0:
        raise ValueError(f"target_zone_size must be positive, got {zone}")

    coords = _normalize_peaks(peaks)
    n = len(coords)
    if n < 2:
        return []

    horizon = min(max_dt, zone)
    hashes: list[Hash] = []
    seen: set[tuple[int, int]] | None = set() if deduplicate else None

    for i, (t1, f1) in enumerate(coords):
        generated = 0
        for j in range(i + 1, n):
            t2, f2 = coords[j]
            delta_t = t2 - t1
            if delta_t < min_dt:
                continue
            if delta_t > horizon:
                break  # coords are sorted by time; no later target qualifies
            packed = pack_hash(f1, f2, delta_t)
            if seen is not None:
                key = (packed, t1)
                if key in seen:
                    continue
                seen.add(key)
            hashes.append(Hash(value=packed, anchor_frame=t1, song_id=song_id))
            generated += 1
            if generated >= fan:
                break

    return hashes


def generate_fingerprints(
    peaks: Sequence[Peak] | np.ndarray,
    *,
    song_id: int | None = None,
    mode: FingerprintMode = "query",
    fan_value: int | None = None,
    min_time_delta: int | None = None,
    max_time_delta: int | None = None,
    target_zone_size: int | None = None,
    deduplicate: bool | None = None,
) -> list[tuple[int, int, int | None]]:
    """Generate ``(hash, time_offset, song_id)`` tuples from spectrogram peaks.

    Args:
        peaks: Sequence of :class:`Peak` objects or ``(N, 3)`` peak array.
        song_id: Song identifier (required when ``mode="index"``; typically
            ``None`` when ``mode="query"``).
        mode: ``"index"`` (requires ``song_id`` and deduplicates by default) or
            ``"query"`` (for short query recordings).
        fan_value: Max target peaks paired per anchor.
        min_time_delta: Minimum frame delta between paired peaks.
        max_time_delta: Maximum frame delta between paired peaks.
        target_zone_size: Target-zone horizon in frames.
        deduplicate: Override duplicate ``(hash, time_offset)`` filtering
            (defaults to ``True`` in ``"index"`` mode, ``False`` in ``"query"``).

    Returns:
        List of ``(hash, time_offset, song_id)`` tuples.
    """
    if mode not in ("index", "query"):
        raise ValueError(f"mode must be 'index' or 'query', got {mode!r}")
    if mode == "index" and song_id is None:
        raise ValueError("song_id is required when mode='index'.")

    dedup = (mode == "index") if deduplicate is None else deduplicate
    hashes = generate_hashes(
        peaks,
        fan_value=fan_value,
        min_time_delta=min_time_delta,
        max_time_delta=max_time_delta,
        target_zone_size=target_zone_size,
        song_id=song_id,
        deduplicate=dedup,
    )
    return [h.as_tuple() for h in hashes]


def hashes_from_spectrogram(
    s_db: np.ndarray,
    *,
    song_id: int | None = None,
    fan_value: int | None = None,
    min_time_delta: int | None = None,
    max_time_delta: int | None = None,
) -> list[Hash]:
    """Convenience: peaks + hashing in one call (used by tests and pipelines)."""
    from .peaks import find_peaks

    return generate_hashes(
        find_peaks(s_db),
        fan_value=fan_value,
        min_time_delta=min_time_delta,
        max_time_delta=max_time_delta,
        song_id=song_id,
    )


def unpack_all(hashes: Sequence[Hash]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised unpack for batch analysis/plotting."""
    if not hashes:
        return (np.empty(0, dtype=np.int64),) * 3
    values = np.array([h.value for h in hashes], dtype=np.int64)
    f1 = (values >> _F1_SHIFT) & _F1_MASK
    dt = (values >> _DT_SHIFT) & _DT_MASK
    f2 = values & _F2_MASK
    return f1, dt, f2


__all__ = [
    "DT_BITS",
    "F1_BITS",
    "F2_BITS",
    "FingerprintMode",
    "Hash",
    "generate_fingerprints",
    "generate_hashes",
    "hashes_from_spectrogram",
    "pack_hash",
    "unpack_all",
    "unpack_hash",
]
