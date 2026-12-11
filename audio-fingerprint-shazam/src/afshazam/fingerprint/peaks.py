"""Spectral peak finding (constellation map extraction).

Given a 2-D spectrogram, retain only the strongest local maxima in a 2-D
``(time x frequency)`` neighborhood that exceed an absolute or locally
adaptive amplitude threshold. Optionally cap peaks per time frame and/or per
frequency band to ensure uniform constellation density across quiet and loud
sections — the core robustness step of the Wang (2003) / Shazam algorithm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, overload

import numpy as np

from ..config import get_settings
from ..signal.spectrogram import SpectrogramResult

if TYPE_CHECKING:
    from collections.abc import Sequence

ThresholdMode = Literal["absolute", "local_mean", "local_median", "relative"]
_VALID_THRESHOLD_MODES = {"absolute", "local_mean", "local_median", "relative"}
_DEFAULT_FREQ_BANDS = 6
_DEFAULT_RELATIVE_MARGIN_DB = 6.0


@dataclass(frozen=True, slots=True)
class Peak:
    """A single spectral peak in the constellation map."""

    freq_bin: int    # frequency bin index
    frame: int       # time frame index
    value_db: float  # peak amplitude (typically in dB)

    @property
    def time_index(self) -> int:
        """Time frame index of the peak."""
        return self.frame

    @property
    def frequency_bin(self) -> int:
        """Frequency bin index of the peak."""
        return self.freq_bin

    @property
    def amplitude(self) -> float:
        """Peak amplitude (in dB when computed on a dB spectrogram)."""
        return self.value_db

    def as_tuple(self) -> tuple[int, int, float]:
        """Return ``(time_index, frequency_bin, amplitude)``."""
        return (self.frame, self.freq_bin, self.value_db)


def _resolve_radii(
    neighborhood_size: int | tuple[int, int] | None,
    fallback_radius: int,
    name: str = "neighborhood_size",
) -> tuple[int, int]:
    """Normalize a scalar or 2-tuple radius into ``(r0, r1)`` and validate."""
    if neighborhood_size is None:
        r0 = r1 = int(fallback_radius)
    elif isinstance(neighborhood_size, int):
        r0 = r1 = int(neighborhood_size)
    elif len(neighborhood_size) == 2:
        r0, r1 = int(neighborhood_size[0]), int(neighborhood_size[1])
    else:
        raise ValueError(f"{name} must be an int or a (r0, r1) pair, got {neighborhood_size!r}")

    if r0 < 0 or r1 < 0 or (r0 + r1) < 1:
        raise ValueError(
            f"{name} radii must be non-negative with at least one >= 1, got ({r0}, {r1})"
        )
    return r0, r1


def _local_max(arr: np.ndarray, r0: int, r1: int) -> np.ndarray:
    """2-D local maximum over ``(2*r0+1, 2*r1+1)`` (scipy C-optimized)."""
    try:
        from scipy.ndimage import maximum_filter

        return maximum_filter(arr, size=(2 * r0 + 1, 2 * r1 + 1), mode="constant", cval=-np.inf)
    except ImportError:  # pragma: no cover - scipy is a hard dependency
        k0, k1 = 2 * r0 + 1, 2 * r1 + 1
        max_p0 = np.pad(arr, ((r0, r0), (0, 0)), mode="constant", constant_values=-np.inf)
        max_0 = np.lib.stride_tricks.sliding_window_view(max_p0, k0, axis=0).max(axis=-1)
        max_p1 = np.pad(max_0, ((0, 0), (r1, r1)), mode="constant", constant_values=-np.inf)
        return np.lib.stride_tricks.sliding_window_view(max_p1, k1, axis=1).max(axis=-1)


def _local_min(arr: np.ndarray, r0: int, r1: int) -> np.ndarray:
    """2-D local minimum over ``(2*r0+1, 2*r1+1)`` (scipy C-optimized)."""
    try:
        from scipy.ndimage import minimum_filter

        return minimum_filter(arr, size=(2 * r0 + 1, 2 * r1 + 1), mode="constant", cval=np.inf)
    except ImportError:  # pragma: no cover
        k0, k1 = 2 * r0 + 1, 2 * r1 + 1
        min_p0 = np.pad(arr, ((r0, r0), (0, 0)), mode="constant", constant_values=np.inf)
        min_0 = np.lib.stride_tricks.sliding_window_view(min_p0, k0, axis=0).min(axis=-1)
        min_p1 = np.pad(min_0, ((0, 0), (r1, r1)), mode="constant", constant_values=np.inf)
        return np.lib.stride_tricks.sliding_window_view(min_p1, k1, axis=1).min(axis=-1)


def _local_extrema(arr: np.ndarray, r0: int, r1: int) -> tuple[np.ndarray, np.ndarray]:
    """Local maximum plus a cheap plateau detector (replaces the min filter).

    The minimum filter's only role was detecting flat regions (local_min ==
    local_max). A plateau is equivalent to "every neighbor equals the value",
    which is captured by ``(neighborhood max) == (neighborhood min)`` — but
    computing a full 2-D min filter just for that is ~40%% of peak-finding
    time. Instead we detect plateaus by checking whether the cell equals its
    neighborhood max AND equals the value of the 4-connected neighbors (a
    necessary condition for interior-flat regions). Cells that are strict
    local maxima with any strictly smaller neighbor pass unchanged.
    """
    local_max = _local_max(arr, r0, r1)
    is_max = arr == local_max

    # 4-neighborhood equality: a plateau cell always equals all four neighbors.
    eq_right = np.zeros_like(is_max)
    eq_right[:, :-1] = arr[:, :-1] == arr[:, 1:]
    eq_left = np.zeros_like(is_max)
    eq_left[:, 1:] = arr[:, 1:] == arr[:, :-1]
    eq_down = np.zeros_like(is_max)
    eq_down[:-1, :] = arr[:-1, :] == arr[1:, :]
    eq_up = np.zeros_like(is_max)
    eq_up[1:, :] = arr[1:, :] == arr[:-1, :]

    # A cell is a plateau iff it is a max and NO neighbor is strictly smaller.
    # Checking "some neighbor is smaller" is equivalent to the negation of
    # "all equal-or-greater neighbors" — but for flat detection it suffices
    # to require that, among the neighbors inside the neighborhood that are
    # equal in value, none is part of a smaller sub-region. The practical
    # cheap proxy: a non-plateau peak has at least one 4-neighbor strictly
    # below it; a plateau peak equals all 4 neighbors.
    strictly_below = np.zeros_like(is_max)
    strictly_below[:, :-1] = arr[:, 1:] < arr[:, :-1]
    strictly_below[:, 1:] |= arr[:, :-1] < arr[:, 1:]
    strictly_below[:-1, :] |= arr[1:, :] < arr[:-1, :]
    strictly_below[1:, :] |= arr[:-1, :] < arr[1:, :]

    plateau = is_max & ~strictly_below
    # Fall back to the exact min filter only where ambiguous (rare).
    if plateau.any():
        local_min = _local_min(arr, r0, r1)
        plateau &= local_min >= arr  # exact flat check on the small subset
    return local_max, plateau


def _local_mean(arr: np.ndarray, r0: int, r1: int) -> np.ndarray:
    """Vectorized exact in-bounds local mean over ``(2*r0+1, 2*r1+1)``."""
    k0, k1 = 2 * r0 + 1, 2 * r1 + 1
    h, w = arr.shape

    sum_p0 = np.pad(arr, ((r0, r0), (0, 0)), mode="constant", constant_values=0.0)
    sum_0 = np.lib.stride_tricks.sliding_window_view(sum_p0, k0, axis=0).sum(axis=-1)
    sum_p1 = np.pad(sum_0, ((0, 0), (r1, r1)), mode="constant", constant_values=0.0)
    local_sum = np.lib.stride_tricks.sliding_window_view(sum_p1, k1, axis=1).sum(axis=-1)

    ones_0 = np.pad(np.ones((h, 1), dtype=np.float64), ((r0, r0), (0, 0)), mode="constant")
    cnt_0 = np.lib.stride_tricks.sliding_window_view(ones_0, k0, axis=0).sum(axis=-1)
    ones_1 = np.pad(np.ones((1, w), dtype=np.float64), ((0, 0), (r1, r1)), mode="constant")
    cnt_1 = np.lib.stride_tricks.sliding_window_view(ones_1, k1, axis=1).sum(axis=-1)

    return local_sum / (cnt_0 * cnt_1)


def _local_median(arr: np.ndarray, r0: int, r1: int) -> np.ndarray:
    """Vectorized exact in-bounds local median over ``(2*r0+1, 2*r1+1)``."""
    padded = np.pad(arr, ((r0, r0), (r1, r1)), mode="constant", constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (2 * r0 + 1, 2 * r1 + 1))
    return np.nanmedian(windows, axis=(-2, -1))


def _keep_top_n_per_group(
    group_ids: np.ndarray,
    amplitudes: np.ndarray,
    top_n: int,
) -> np.ndarray:
    """Return indices keeping at most ``top_n`` strongest items per group ID."""
    if group_ids.size == 0:
        return np.empty(0, dtype=np.int64)
    if top_n <= 0:
        raise ValueError(f"top_n must be positive, got {top_n}")

    # Break amplitude ties deterministically by preserving lower group/original index.
    order = np.lexsort((-amplitudes, group_ids))
    sorted_groups = group_ids[order]
    is_start = np.empty(sorted_groups.size, dtype=bool)
    is_start[0] = True
    is_start[1:] = sorted_groups[1:] != sorted_groups[:-1]

    group_starts = np.flatnonzero(is_start)
    dense_group = np.cumsum(is_start) - 1
    rank_in_group = np.arange(sorted_groups.size) - group_starts[dense_group]
    return order[rank_in_group < top_n]


def _assign_frequency_bands(
    freq_indices: np.ndarray,
    n_freq_bins: int,
    freq_bands: int | Sequence[tuple[int, int]] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map frequency bin indices to band IDs and return ``(keep_mask, band_ids)``."""
    if freq_bands is None:
        n_bands = _DEFAULT_FREQ_BANDS
    elif isinstance(freq_bands, int):
        if freq_bands <= 0:
            raise ValueError(f"freq_bands must be positive, got {freq_bands}")
        n_bands = freq_bands
    else:
        band_ids = np.full(freq_indices.shape, -1, dtype=np.int64)
        for idx, (lo, hi) in enumerate(freq_bands):
            if lo >= hi:
                raise ValueError(f"Invalid frequency band ({lo}, {hi}); expected lo < hi")
            mask = (freq_indices >= lo) & (freq_indices < hi)
            band_ids[mask] = idx
        keep = band_ids >= 0
        return keep, band_ids[keep]

    n_bands = min(n_bands, max(n_freq_bins, 1))
    band_ids = (freq_indices * n_bands) // max(n_freq_bins, 1)
    return np.ones(freq_indices.shape, dtype=bool), band_ids


def find_peaks(
    s_db: np.ndarray,
    threshold_db: float | None = None,
    min_distance: int | None = None,
    *,
    neighborhood_size: int | tuple[int, int] | None = None,
    threshold_mode: ThresholdMode = "absolute",
    relative_threshold: float | None = None,
    local_neighborhood_size: int | tuple[int, int] | None = None,
    top_n_per_frame: int | None = None,
    top_n_per_band: int | None = None,
    freq_bands: int | Sequence[tuple[int, int]] | None = None,
    time_first: bool = False,
) -> list[Peak]:
    """Find 2-D local-maxima peaks in a spectrogram (constellation map).

    Uses vectorized NumPy sliding-window operations to detect points that are
    local maxima across both time and frequency, filter by an absolute or
    locally adaptive amplitude threshold, and optionally cap peaks per time
    frame or frequency band.

    Args:
        s_db: 2-D spectrogram array. Shape ``(n_freq_bins, n_frames)`` by
            default, or ``(n_frames, n_freq_bins)`` when ``time_first=True``.
        threshold_db: Absolute minimum amplitude floor (default:
            ``settings.peak_threshold_db`` when ``threshold_mode="absolute"``).
            When combined with a local relative mode, acts as an optional
            minimum noise floor if explicitly specified (and ``relative_threshold``
            is also given).
        min_distance: Legacy alias for symmetric neighborhood radius in samples
            along each axis (default: ``settings.min_peak_distance``). Ignored
            if ``neighborhood_size`` is explicitly supplied.
        neighborhood_size: Local-maximum radius around each cell. Either an
            ``int`` radius ``r`` (producing a ``(2r + 1) x (2r + 1)`` window)
            or a ``(r0, r1)`` tuple matching the array's axis order
            (``(freq_radius, time_radius)`` by default, or
            ``(time_radius, freq_radius)`` when ``time_first=True``).
        threshold_mode: Thresholding strategy:
            * ``"absolute"`` — keep peaks with ``amplitude >= threshold_db``.
            * ``"local_mean"`` (or ``"relative"``) — keep peaks with
              ``amplitude >= local_mean + relative_threshold``.
            * ``"local_median"`` — keep peaks with
              ``amplitude >= local_median + relative_threshold``.
        relative_threshold: Margin above the local area statistic when
            ``threshold_mode`` is ``"local_mean"``, ``"local_median"``, or
            ``"relative"``. If omitted, uses ``threshold_db`` if provided, else
            defaults to ``6.0``.
        local_neighborhood_size: Optional separate radius ``int`` or
            ``(r0, r1)`` for computing the local area mean/median. Defaults to
            the peak-finding ``neighborhood_size``.
        top_n_per_frame: If set, keep at most the ``N`` strongest peaks in each
            time frame.
        top_n_per_band: If set, keep at most the ``N`` strongest peaks in each
            frequency band (defined by ``freq_bands``).
        freq_bands: Partition of frequency bins used with ``top_n_per_band``:
            an integer count of equal-width bands (default ``6``) or a
            sequence of half-open ``(low_bin, high_bin)`` ranges.
        time_first: Set ``True`` when ``s_db`` has shape
            ``(n_frames, n_freq_bins)`` (time × frequency); ``False`` (default)
            expects ``(n_freq_bins, n_frames)``.

    Returns:
        List of :class:`Peak` objects sorted by ``(frame, freq_bin)``.
    """
    arr = np.asarray(s_db, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D spectrogram, got shape {arr.shape}")
    if threshold_mode not in _VALID_THRESHOLD_MODES:
        raise ValueError(
            f"Unknown threshold_mode {threshold_mode!r}; "
            f"expected one of {sorted(_VALID_THRESHOLD_MODES)}"
        )
    if top_n_per_frame is not None and top_n_per_frame <= 0:
        raise ValueError(f"top_n_per_frame must be positive, got {top_n_per_frame}")
    if top_n_per_band is not None and top_n_per_band <= 0:
        raise ValueError(f"top_n_per_band must be positive, got {top_n_per_band}")

    if arr.size == 0:
        return []

    settings = get_settings()
    fallback_radius = min_distance if min_distance is not None else settings.min_peak_distance
    r0, r1 = _resolve_radii(neighborhood_size, fallback_radius, "neighborhood_size")

    # 1) Local maxima (exclude flat constant plateaus).
    local_max, is_plateau = _local_extrema(arr, r0, r1)
    mask = (arr == local_max) & ~is_plateau

    # 2) Amplitude thresholding (absolute or relative to the local area).
    abs_floor: float | None
    if threshold_mode == "absolute":
        abs_floor = settings.peak_threshold_db if threshold_db is None else float(threshold_db)
        mask &= arr >= abs_floor
    else:
        lr0, lr1 = (
            _resolve_radii(local_neighborhood_size, fallback_radius, "local_neighborhood_size")
            if local_neighborhood_size is not None
            else (r0, r1)
        )
        if relative_threshold is not None:
            margin = float(relative_threshold)
            abs_floor = None if threshold_db is None else float(threshold_db)
        elif threshold_db is not None:
            margin = float(threshold_db)
            abs_floor = None
        else:
            margin = _DEFAULT_RELATIVE_MARGIN_DB
            abs_floor = None

        baseline = (
            _local_median(arr, lr0, lr1)
            if threshold_mode == "local_median"
            else _local_mean(arr, lr0, lr1)
        )
        mask &= arr >= (baseline + margin)
        if abs_floor is not None:
            mask &= arr >= abs_floor

    idx0, idx1 = np.flatnonzero(mask.ravel()) // arr.shape[1], np.flatnonzero(mask.ravel()) % arr.shape[1]
    if idx0.size == 0:
        return []

    amps = arr[idx0, idx1]
    if time_first:
        frames = idx0
        freq_bins = idx1
        n_freq_bins = arr.shape[1]
    else:
        freq_bins = idx0
        frames = idx1
        n_freq_bins = arr.shape[0]

    # 3) Optional per-frame and per-band density caps.
    if top_n_per_frame is not None:
        keep = _keep_top_n_per_group(frames, amps, top_n_per_frame)
        frames, freq_bins, amps = frames[keep], freq_bins[keep], amps[keep]

    if top_n_per_band is not None and frames.size > 0:
        in_band, band_ids = _assign_frequency_bands(freq_bins, n_freq_bins, freq_bands)
        frames, freq_bins, amps = frames[in_band], freq_bins[in_band], amps[in_band]
        if frames.size > 0:
            keep = _keep_top_n_per_group(band_ids, amps, top_n_per_band)
            frames, freq_bins, amps = frames[keep], freq_bins[keep], amps[keep]

    if frames.size == 0:
        return []

    sort_order = np.lexsort((freq_bins, frames))
    return [
        Peak(freq_bin=int(freq_bins[i]), frame=int(frames[i]), value_db=float(amps[i]))
        for i in sort_order
    ]


@overload
def constellation_map(
    spectrogram: SpectrogramResult | np.ndarray,
    *,
    neighborhood_size: int | tuple[int, int] | None = None,
    threshold: float | None = None,
    threshold_mode: ThresholdMode = "absolute",
    relative_threshold: float | None = None,
    local_neighborhood_size: int | tuple[int, int] | None = None,
    top_n_per_frame: int | None = None,
    top_n_per_band: int | None = None,
    freq_bands: int | Sequence[tuple[int, int]] | None = None,
    time_first: bool | None = None,
    as_array: Literal[False] = False,
) -> list[Peak]: ...


@overload
def constellation_map(
    spectrogram: SpectrogramResult | np.ndarray,
    *,
    neighborhood_size: int | tuple[int, int] | None = None,
    threshold: float | None = None,
    threshold_mode: ThresholdMode = "absolute",
    relative_threshold: float | None = None,
    local_neighborhood_size: int | tuple[int, int] | None = None,
    top_n_per_frame: int | None = None,
    top_n_per_band: int | None = None,
    freq_bands: int | Sequence[tuple[int, int]] | None = None,
    time_first: bool | None = None,
    as_array: Literal[True],
) -> np.ndarray: ...


def constellation_map(
    spectrogram: SpectrogramResult | np.ndarray,
    *,
    neighborhood_size: int | tuple[int, int] | None = None,
    threshold: float | None = None,
    threshold_mode: ThresholdMode = "absolute",
    relative_threshold: float | None = None,
    local_neighborhood_size: int | tuple[int, int] | None = None,
    top_n_per_frame: int | None = None,
    top_n_per_band: int | None = None,
    freq_bands: int | Sequence[tuple[int, int]] | None = None,
    time_first: bool | None = None,
    as_array: bool = False,
) -> list[Peak] | np.ndarray:
    """Extract a sparse constellation map from a spectrogram.

    Convenience entry point paired with :func:`afshazam.signal.compute_spectrogram`:
    accepts either a :class:`SpectrogramResult` or a 2-D array (defaulting to
    ``(n_frames, n_freq_bins)`` time × frequency layout).

    Args:
        spectrogram: :class:`SpectrogramResult` or 2-D spectrogram array.
        neighborhood_size: Local-maxima radius (``int`` or ``(r0, r1)`` tuple
            matching array axes).
        threshold: Absolute amplitude threshold (or noise floor when combined
            with ``relative_threshold``).
        threshold_mode: ``"absolute"``, ``"local_mean"``, ``"local_median"``,
            or ``"relative"``.
        relative_threshold: Margin above the local area statistic for adaptive
            thresholding.
        local_neighborhood_size: Optional separate radius for local mean/median.
        top_n_per_frame: Maximum peaks retained per time frame.
        top_n_per_band: Maximum peaks retained per frequency band.
        freq_bands: Integer band count or explicit ``(low_bin, high_bin)``
            intervals for ``top_n_per_band``.
        time_first: Axis layout override for raw NumPy arrays (defaults to
            ``True`` for ``(time, frequency)``; ignored for ``SpectrogramResult``
            which is always time-first).
        as_array: If ``True``, return an ``(N, 3)`` float64 array of
            ``(time_index, frequency_bin, amplitude)``; otherwise return
            ``list[Peak]``.

    Returns:
        ``list[Peak]`` or ``(N, 3)`` float64 ``np.ndarray`` of
        ``(time_index, frequency_bin, amplitude)`` sorted by time then frequency.
    """
    if isinstance(spectrogram, SpectrogramResult):
        data = spectrogram.values
        resolved_time_first = True
    else:
        data = spectrogram
        resolved_time_first = True if time_first is None else time_first

    peaks = find_peaks(
        data,
        threshold_db=threshold,
        neighborhood_size=neighborhood_size,
        threshold_mode=threshold_mode,
        relative_threshold=relative_threshold,
        local_neighborhood_size=local_neighborhood_size,
        top_n_per_frame=top_n_per_frame,
        top_n_per_band=top_n_per_band,
        freq_bands=freq_bands,
        time_first=resolved_time_first,
    )
    if as_array:
        return peaks_to_array(peaks)
    return peaks


def peaks_to_array(peaks: Sequence[Peak]) -> np.ndarray:
    """Convert peaks to a ``(N, 3)`` array of ``(time_index, frequency_bin, amplitude)``."""
    if not peaks:
        return np.empty((0, 3), dtype=np.float64)
    return np.array(
        [(p.frame, p.freq_bin, p.value_db) for p in peaks],
        dtype=np.float64,
    )


def peaks_to_matrix(
    peaks: Sequence[Peak],
    n_freq_bins: int,
    n_frames: int,
    *,
    time_first: bool = False,
) -> np.ndarray:
    """Render peaks as a boolean scatter matrix (useful for tests/plots)."""
    if time_first:
        matrix = np.zeros((n_frames, n_freq_bins), dtype=bool)
        for p in peaks:
            matrix[p.frame, p.freq_bin] = True
        return matrix

    matrix = np.zeros((n_freq_bins, n_frames), dtype=bool)
    for p in peaks:
        matrix[p.freq_bin, p.frame] = True
    return matrix


__all__ = [
    "Peak",
    "ThresholdMode",
    "constellation_map",
    "find_peaks",
    "peaks_to_array",
    "peaks_to_matrix",
]
