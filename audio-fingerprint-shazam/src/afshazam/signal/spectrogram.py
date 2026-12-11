"""Spectrogram construction: STFT -> magnitude/power -> optional dB scale.

Provides both:

* :func:`compute_spectrogram` — the general-purpose signal-processing pipeline
  returning a :class:`SpectrogramResult` with shape ``(n_frames, n_freq_bins)``
  (time frames x frequency bins) alongside its time and frequency axes.
* :func:`spectrogram` — the compact ``(n_freq_bins, n_frames)`` dB spectrogram
  helper consumed by the downstream peak-finding fingerprinter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import get_settings
from .stft import frequencies as bin_frequencies
from .stft import resolve_stft_params, stft


@dataclass(frozen=True, slots=True)
class SpectrogramResult:
    """Output of :func:`compute_spectrogram`.

    Attributes:
        values: 2-D array of shape ``(n_frames, n_freq_bins)`` — rows are
            time frames and columns are frequency bins.
        times: 1-D array of frame timestamps in seconds, shape ``(n_frames,)``.
        frequencies: 1-D array of bin frequencies in Hz, shape ``(n_freq_bins,)``.
        sample_rate: Sample rate in Hz.
        n_fft: FFT size used for the DFT.
        window_size: Sliding window length in samples.
        hop_length: Hop size between consecutive frames in samples.
        window: Window function name (e.g. ``"hamming"``).
        power: ``True`` if values represent power (|X|^2), ``False`` for magnitude (|X|).
        db_scale: ``True`` if values are in decibels (dB).
    """

    values: np.ndarray
    times: np.ndarray
    frequencies: np.ndarray
    sample_rate: int
    n_fft: int
    window_size: int
    hop_length: int
    window: str
    power: bool
    db_scale: bool

    def __iter__(self):
        """Tuple-style unpacking: ``spec, times, freqs = compute_spectrogram(...)``."""
        return iter((self.values, self.times, self.frequencies))


def _to_db(
    values: np.ndarray,
    multiplier: float,
    floor_db: float | None,
    amin: float,
) -> np.ndarray:
    """Shared linear-to-decibel conversion relative to the array maximum."""
    if amin <= 0:
        raise ValueError("amin must be positive.")
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    ref = max(float(np.max(arr)), amin)
    db = multiplier * np.log10(np.maximum(arr, amin) / ref)
    if floor_db is not None:
        return np.maximum(db, floor_db)
    return db


def magnitude_to_db(
    magnitude: np.ndarray,
    floor_db: float | None = -20.0,
    amin: float = 1e-10,
) -> np.ndarray:
    """Convert a linear magnitude spectrogram to decibels with an optional floor.

    ``amin`` matches librosa's default; ``floor_db`` is relative to the
    maximum of the spectrogram, so quiet recordings are not lost.
    """
    return _to_db(magnitude, multiplier=20.0, floor_db=floor_db, amin=amin)


def power_to_db(
    power: np.ndarray,
    floor_db: float | None = -80.0,
    amin: float = 1e-10,
) -> np.ndarray:
    """Convert a linear power spectrogram to decibels with an optional floor."""
    return _to_db(power, multiplier=10.0, floor_db=floor_db, amin=amin)


def compute_spectrogram(
    samples: np.ndarray,
    sample_rate: int | None = None,
    *,
    n_fft: int | None = None,
    window_size: int | None = None,
    hop_length: int | None = None,
    window: str | None = None,
    power: bool = False,
    to_db: bool = False,
    floor_db: float | None = -80.0,
    amin: float = 1e-10,
    center: bool = True,
) -> SpectrogramResult:
    """Run the full STFT -> magnitude/power -> optional dB spectrogram pipeline.

    Args:
        samples: 1-D mono float array.
        sample_rate: Sample rate of ``samples`` in Hz (default: settings).
        n_fft: FFT size in samples (default: settings or ``window_size``).
        window_size: Sliding window size in samples (default: settings or ``n_fft``).
        hop_length: Samples between successive frames (default: settings).
        window: Window function name (default: settings, ``"hamming"``).
        power: If ``True``, compute the power spectrogram ``|STFT|^2``;
            if ``False`` (default), compute the magnitude spectrogram ``|STFT|``.
        to_db: If ``True``, convert values to decibels relative to the peak.
        floor_db: Minimum dB floor when ``to_db=True`` (``None`` disables clipping).
        amin: Numerical floor before taking ``log10``.
        center: Pad the signal so frame ``k`` is centered at ``k * hop_length``.

    Returns:
        :class:`SpectrogramResult` (tuple-unpackable as
        ``(values, times, frequencies)``) where ``values`` has shape
        ``(n_frames, n_freq_bins)``.
    """
    params = resolve_stft_params(
        sample_rate=sample_rate,
        n_fft=n_fft,
        window_size=window_size,
        hop_length=hop_length,
        window=window,
    )
    spectrum, times, freqs = stft(
        samples,
        params.sample_rate,
        n_fft=params.n_fft,
        window_size=params.window_size,
        hop_length=params.hop_length,
        window=params.window,
        center=center,
    )
    values = np.abs(spectrum)
    if power:
        values = values ** 2
    if to_db:
        if power:
            values = power_to_db(values, floor_db=floor_db, amin=amin * amin)
        else:
            values = magnitude_to_db(values, floor_db=floor_db, amin=amin)

    return SpectrogramResult(
        values=values,
        times=times,
        frequencies=freqs,
        sample_rate=params.sample_rate,
        n_fft=params.n_fft,
        window_size=params.window_size,
        hop_length=params.hop_length,
        window=params.window,
        power=power,
        db_scale=to_db,
    )


def spectrogram(
    samples: np.ndarray,
    sample_rate: int | None = None,
    *,
    n_fft: int | None = None,
    window_size: int | None = None,
    hop_length: int | None = None,
    window: str | None = None,
    power: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the log-magnitude (dB) spectrogram used for peak finding.

    Args:
        samples: 1-D mono float array.
        sample_rate: Sample rate (default: settings).
        n_fft: Optional FFT size override.
        window_size: Optional window size override.
        hop_length: Optional hop length override.
        window: Optional window type override.
        power: Whether to compute power before converting to dB.

    Returns:
        Tuple ``(S_db, freqs)``:

        * ``S_db`` shape ``(n_freq_bins, n_frames)``, clipped at
          ``settings.peak_threshold_db`` as the floor.
        * ``freqs`` shape ``(n_freq_bins,)``.
    """
    settings = get_settings()
    result = compute_spectrogram(
        samples,
        sample_rate,
        n_fft=n_fft,
        window_size=window_size,
        hop_length=hop_length,
        window=window,
        power=power,
        to_db=True,
        floor_db=settings.peak_threshold_db,
    )
    return result.values.T, result.frequencies


def spectrogram_from_file(path: str, sample_rate: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Convenience: file -> (log spectrogram, frequencies).

    TODO: add a cached variant for repeated queries in the demo.
    """
    from ..audio.loader import load_audio  # local import avoids cycle

    settings = get_settings()
    rate = sample_rate or settings.sample_rate
    audio = load_audio(path, rate)
    return spectrogram(audio.samples, rate)


def spectrogram_frames_per_second(sample_rate: int | None = None, hop_length: int | None = None) -> float:
    """Time resolution of spectrogram frames, in frames per second."""
    settings = get_settings()
    rate = sample_rate or settings.sample_rate
    hop = hop_length or settings.hop_length
    return rate / hop


def spectrogram_hz_per_bin(sample_rate: int | None = None, n_fft: int | None = None) -> float:
    """Frequency resolution of spectrogram bins, in Hz per bin."""
    settings = get_settings()
    rate = sample_rate or settings.sample_rate
    fft_size = n_fft or settings.n_fft
    return rate / fft_size


__all__ = [
    "SpectrogramResult",
    "bin_frequencies",
    "compute_spectrogram",
    "magnitude_to_db",
    "power_to_db",
    "spectrogram",
    "spectrogram_frames_per_second",
    "spectrogram_from_file",
    "spectrogram_hz_per_bin",
]
