"""Synthetic test-signal generation.

Pure-NumPy generators for deterministic, mathematically-known signals —
the fixtures that make every DSP stage unit-testable without any audio
assets. All generators accept a ``seed`` (deterministic noise) and return
mono float32 arrays in ``[-1, 1]``.

Typical use in tests::

    from afshazam.audio.synth import sine_wave, chirp, write_wav

    samples, rate = sine_wave(freq=440, duration=1.0)
    path = write_wav(samples, rate, tmp_path / "tone.wav")
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..config import get_settings

if TYPE_CHECKING:
    from collections.abc import Sequence


def _default_rate(sample_rate: int | None) -> int:
    return sample_rate if sample_rate is not None else get_settings().sample_rate


def sine_wave(freq: float = 440.0, duration: float = 1.0,
              sample_rate: int | None = None, amplitude: float = 0.5,
              phase: float = 0.0, seed: int | None = None,
              noise_level: float = 0.0) -> np.ndarray:
    """Generate a (optionally noisy) sine tone.

    Args:
        freq: Tone frequency in Hz (must be < sample_rate / 2).
        duration: Length in seconds.
        sample_rate: Rate in Hz (default: settings).
        amplitude: Peak amplitude in ``[0, 1]``.
        phase: Initial phase in radians.
        seed: If given (with ``noise_level > 0``), noise is deterministic.
        noise_level: Std-dev of additive Gaussian noise, relative to amplitude.

    Returns:
        1-D float32 array of ``duration * sample_rate`` samples.
    """
    rate = _default_rate(sample_rate)
    if not 0 < freq < rate / 2:
        raise ValueError(f"freq must be in (0, Nyquist) = (0, {rate / 2}), got {freq}")

    t = np.arange(int(duration * rate), dtype=np.float64) / rate
    signal = amplitude * np.sin(2 * np.pi * freq * t + phase)
    if noise_level > 0:
        rng = np.random.default_rng(seed)
        signal = signal + noise_level * amplitude * rng.standard_normal(t.size)
    return signal.astype(np.float32)


def sine_mix(freqs: Sequence[float], duration: float = 1.0,
             sample_rate: int | None = None,
             amplitudes: Sequence[float] | None = None) -> np.ndarray:
    """Sum of sine tones — a rich, controllable 'song-like' spectrum.

    Args:
        freqs: Component frequencies in Hz.
        duration: Length in seconds.
        sample_rate: Rate (default: settings).
        amplitudes: Per-component amplitudes; defaults to equal.

    Returns:
        1-D float32 array, peak-normalized to 0.95.
    """
    rate = _default_rate(sample_rate)
    if amplitudes is None:
        amplitudes = [1.0] * len(freqs)
    if len(amplitudes) != len(freqs):
        raise ValueError("amplitudes must match freqs in length")

    t = np.arange(int(duration * rate), dtype=np.float64) / rate
    signal = sum(a * np.sin(2 * np.pi * f * t) for f, a in zip(freqs, amplitudes, strict=True))
    peak = float(np.max(np.abs(signal))) or 1.0
    normalized = np.asarray(0.95 * signal / peak, dtype=np.float64)
    return normalized.astype(np.float32)


def chirp(start_freq: float = 100.0, end_freq: float = 4000.0, duration: float = 2.0,
          sample_rate: int | None = None, amplitude: float = 0.8,
          method: str = "linear") -> np.ndarray:
    """Frequency sweep — moves energy through the whole fingerprint band.

    Useful for testing that peak detection covers all frequency bins and
    that time-shifted queries still match.

    Args:
        start_freq: Sweep start in Hz.
        end_freq: Sweep end in Hz.
        duration: Length in seconds.
        sample_rate: Rate (default: settings).
        amplitude: Peak amplitude in ``[0, 1]``.
        method: ``"linear"`` (f ∝ t) or ``"logarithmic"`` (f ∝ exp(t)).

    Returns:
        1-D float32 array.
    """
    rate = _default_rate(sample_rate)
    t = np.arange(int(duration * rate), dtype=np.float64) / rate

    from scipy.signal import chirp as _chirp

    signal = amplitude * _chirp(t, f0=start_freq, f1=end_freq, t1=duration, method=method)
    return signal.astype(np.float32)


def stereo_signal(left: np.ndarray, right: np.ndarray | None = None) -> np.ndarray:
    """Build a stereo ``(N, 2)`` array from two mono channels.

    Args:
        left: Left-channel samples.
        right: Right-channel samples; defaults to a copy of ``left``.

    Returns:
        ``(N, 2)`` float32 array — feeds ``to_mono``/loader tests.
    """
    if right is None:
        right = left.copy()
    n = min(len(left), len(right))
    return np.column_stack([left[:n], right[:n]]).astype(np.float32)


def white_noise(duration: float = 1.0, sample_rate: int | None = None,
                amplitude: float = 0.3, seed: int = 0) -> np.ndarray:
    """Band-unlimited white noise — the 'unknown song' for negative tests.

    Args:
        duration: Length in seconds.
        sample_rate: Rate (default: settings).
        amplitude: Peak amplitude.
        seed: RNG seed (0 → deterministic).

    Returns:
        1-D float32 array.
    """
    rate = _default_rate(sample_rate)
    rng = np.random.default_rng(seed)
    signal = amplitude * rng.standard_normal(int(duration * rate))
    # Gaussian tails can exceed ±amplitude; clip to the documented [-1, 1] range.
    return np.clip(signal, -1.0, 1.0).astype(np.float32)


def silence(duration: float = 1.0, sample_rate: int | None = None) -> np.ndarray:
    """Exactly-zero samples (silence edge-case tests)."""
    rate = _default_rate(sample_rate)
    return np.zeros(int(duration * rate), dtype=np.float32)


def click_train(duration: float = 1.0, interval: float = 0.05,
                sample_rate: int | None = None, amplitude: float = 0.9) -> np.ndarray:
    """Impulse train — sharp broadband transients at fixed intervals.

    Good for verifying that transient peaks land on exact frames.

    Args:
        duration: Length in seconds.
        interval: Seconds between clicks.
        sample_rate: Rate (default: settings).
        amplitude: Peak amplitude of each click.

    Returns:
        1-D float32 array.
    """
    rate = _default_rate(sample_rate)
    signal = np.zeros(int(duration * rate), dtype=np.float32)
    step = max(int(interval * rate), 1)
    signal[::step] = amplitude
    return signal


def write_wav(samples: np.ndarray, sample_rate: int, path: str | Path) -> Path:
    """Write samples to a 16-bit PCM WAV file (test-fixture helper).

    Args:
        samples: Mono ``(N,)`` or stereo ``(N, 2)`` array.
        sample_rate: Rate in Hz.
        path: Destination file path.

    Returns:
        The resolved path (for chaining in fixtures).
    """
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), samples, sample_rate, subtype="PCM_16")
    return path


__all__ = [
    "chirp",
    "click_train",
    "silence",
    "sine_mix",
    "sine_wave",
    "stereo_signal",
    "white_noise",
    "write_wav",
]
