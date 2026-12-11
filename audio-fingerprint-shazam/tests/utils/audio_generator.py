"""Deterministic test-audio generation utilities.

Everything here is pure NumPy + soundfile, seeded where randomness is
involved, so tests are reproducible bit-for-bit. The generators mirror the
public ``afshazam.audio.synth`` API (which they deliberately do not import
beyond the writing helper) so the test suite stays independent of the code
under test where practical.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

# Canonical test sample rate — matches "fast"-quality settings and keeps DSP
# tests cheap. The pipeline default (22050 Hz) is exercised via settings, not
# here.
TEST_RATE = 22050


# ── Core generators ──────────────────────────────────────────────────


def sine_wave(freq: float, duration: float, sample_rate: int = TEST_RATE,
              amplitude: float = 0.5, phase: float = 0.0) -> np.ndarray:
    """Pure sine tone — returns float32 mono in [-1, 1]."""
    if not 0 < freq < sample_rate / 2:
        raise ValueError(f"freq {freq} Hz out of (0, Nyquist={sample_rate/2})")
    t = np.arange(int(duration * sample_rate)) / sample_rate
    return (amplitude * np.sin(2 * np.pi * freq * t + phase)).astype(np.float32)


def sine_mix(freqs: Sequence[float], duration: float,
             sample_rate: int = TEST_RATE,
             amplitudes: Sequence[float] | None = None) -> np.ndarray:
    """Sum of tones (harmonic content), peak-normalized to 0.95."""
    if amplitudes is None:
        amplitudes = [1.0] * len(freqs)
    if len(amplitudes) != len(freqs):
        raise ValueError("amplitudes must match freqs in length")
    t = np.arange(int(duration * sample_rate)) / sample_rate
    signal = sum(a * np.sin(2 * np.pi * f * t)
                 for f, a in zip(freqs, amplitudes, strict=True))
    peak = float(np.max(np.abs(signal))) or 1.0
    return (0.95 * signal / peak).astype(np.float32)


def chirp(start_freq: float, end_freq: float, duration: float,
          sample_rate: int = TEST_RATE, amplitude: float = 0.8) -> np.ndarray:
    """Linear frequency sweep — moves energy across the fingerprint band."""
    from scipy.signal import chirp as _chirp

    t = np.arange(int(duration * sample_rate)) / sample_rate
    return (amplitude * _chirp(t, f0=start_freq, f1=end_freq, t1=duration,
                               method="linear")).astype(np.float32)


def white_noise(duration: float, sample_rate: int = TEST_RATE,
                amplitude: float = 0.3, seed: int = 0) -> np.ndarray:
    """Band-unlimited white noise ('unknown song' for negative tests)."""
    rng = np.random.default_rng(seed)
    return np.clip(amplitude * rng.standard_normal(int(duration * sample_rate)),
                   -1.0, 1.0).astype(np.float32)


def pink_noise(duration: float, sample_rate: int = TEST_RATE,
               amplitude: float = 0.3, seed: int = 0) -> np.ndarray:
    """1/f-shaped pink noise via FFT-domain filtering (more 'music-like')."""
    rng = np.random.default_rng(seed)
    n = int(duration * sample_rate)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    # Scale amplitude ∝ 1/sqrt(f) to approximate a 1/f power envelope.
    shaping = np.where(freqs > 0, 1.0 / np.sqrt(np.maximum(freqs, 1.0)), 0.0)
    shaped = np.fft.irfft(spectrum * shaping, n=n)
    peak = float(np.max(np.abs(shaped))) or 1.0
    return (amplitude * shaped / peak).astype(np.float32)


def silence(duration: float, sample_rate: int = TEST_RATE) -> np.ndarray:
    """Exactly zero samples."""
    return np.zeros(int(duration * sample_rate), dtype=np.float32)


def near_silence(duration: float, sample_rate: int = TEST_RATE,
                 level: float = 1e-7, seed: int = 0) -> np.ndarray:
    """Practically inaudible dither (below the fingerprint silence gate)."""
    rng = np.random.default_rng(seed)
    return (level * rng.standard_normal(int(duration * sample_rate))).astype(np.float32)


def add_white_noise(signal: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    """Mix white noise into ``signal`` at the requested signal-to-noise ratio."""
    rng = np.random.default_rng(seed)
    sig_power = float(np.mean(np.asarray(signal, dtype=np.float64) ** 2)) or 1e-12
    noise_power = sig_power * 10 ** (-snr_db / 10.0)
    noise = rng.standard_normal(signal.size) * np.sqrt(noise_power)
    return np.clip(signal + noise, -1.0, 1.0).astype(np.float32)


def add_reverb(signal: np.ndarray, sample_rate: int = TEST_RATE,
               decay: float = 0.35, delay_ms: float = 80.0) -> np.ndarray:
    """Simple single-tap feedback reverb (comb filter) for distortion tests."""
    delay = max(int(delay_ms / 1000.0 * sample_rate), 1)
    out = np.asarray(signal, dtype=np.float64).copy()
    if delay < out.size:
        out[delay:] += decay * out[:-delay]
    peak = float(np.max(np.abs(out))) or 1.0
    return (out / peak * 0.95).astype(np.float32)


def change_speed(signal: np.ndarray, factor: float) -> np.ndarray:
    """Naive resample-style speed change (pitch shifts too — worst case)."""
    n_out = int(len(signal) / factor)
    idx = np.linspace(0, len(signal) - 1, n_out)
    return np.interp(idx, np.arange(len(signal)), signal).astype(np.float32)


def change_volume(signal: np.ndarray, gain: float) -> np.ndarray:
    """Scale amplitude (normalized fingerprints should be invariant to this)."""
    return (np.asarray(signal, dtype=np.float64) * gain).astype(np.float32)


def structured_song(duration: float = 6.0, sample_rate: int = TEST_RATE,
                    seed: int = 42) -> np.ndarray:
    """Deterministic mini-'song': verse (two tones) then chorus (three tones).

    Alternating sections at known frequencies give the constellation map a
    rich, repeatable structure — ideal for pipeline/e2e tests.
    """
    rng = np.random.default_rng(seed)
    sections = [
        [220.0, 440.0],          # A2 + A4
        [261.63, 523.25, 659.26],  # C-major-ish chord
        [196.0, 392.0],          # G2 + G4
        [329.63, 659.26, 880.0],  # E-major-ish chord
    ]
    section_len = duration / len(sections)
    parts = []
    for freqs in sections:
        t = np.arange(int(section_len * sample_rate)) / sample_rate
        base = sum(np.sin(2 * np.pi * f * t) for f in freqs)
        base += 0.05 * rng.standard_normal(t.size)  # light 'instrument' noise
        peak = float(np.max(np.abs(base))) or 1.0
        parts.append(0.7 * base / peak)
    return np.concatenate(parts).astype(np.float32)


# ── Persistence ──────────────────────────────────────────────────────


def write_wav(samples: np.ndarray, sample_rate: int, path: str | Path) -> Path:
    """Write 16-bit PCM WAV; creates parent directories. Returns the path."""
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), samples, sample_rate, subtype="PCM_16")
    return path


__all__ = [
    "TEST_RATE",
    "add_reverb",
    "add_white_noise",
    "change_speed",
    "change_volume",
    "chirp",
    "near_silence",
    "pink_noise",
    "silence",
    "sine_mix",
    "sine_wave",
    "structured_song",
    "white_noise",
    "write_wav",
]
