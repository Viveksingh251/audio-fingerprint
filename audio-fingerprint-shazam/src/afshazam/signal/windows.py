"""Window functions and sliding-window framing used by the STFT stage.

Kept separate from ``stft.py`` so window behaviour (symmetry, periodicity,
side-lobe attenuation / spectral leakage) can be tested in isolation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

PadMode = Literal[
    "constant", "edge", "linear_ramp", "maximum", "mean",
    "median", "minimum", "reflect", "symmetric", "wrap", "empty",
]

_WINDOW_FUNCTIONS: dict[str, Callable[[int], np.ndarray]] = {
    "hann": np.hanning,
    "hamming": np.hamming,
    "blackman": np.blackman,
    "box": np.ones,
    "rect": np.ones,
    "rectangular": np.ones,
}


def make_window(name: str, length: int, *, periodic: bool = True) -> np.ndarray:
    """Return an analysis window of ``length`` samples.

    Tapering frames with a smooth window (Hamming preferred for audio
    fingerprinting due to its ~43 dB first side-lobe attenuation) suppresses
    spectral leakage caused by finite-length frame truncation.

    Periodic windows are used by default (like ``scipy.signal.stft``) so
    overlapping frames tile the signal without boundary amplitude modulation.

    Args:
        name: ``"hamming"``, ``"hann"``, ``"blackman"``, or ``"box"``
            (``"rect"`` / ``"rectangular"`` accepted as aliases for ``"box"``).
        length: Window length in samples (must be positive).
        periodic: If ``True``, generate a DFT-even (periodic) window;
            otherwise generate a symmetric window.

    Returns:
        1-D float64 window of shape ``(length,)``.
    """
    if length <= 0:
        raise ValueError("Window length must be positive.")

    key = name.strip().lower()
    if key not in _WINDOW_FUNCTIONS:
        valid = sorted({"hann", "hamming", "blackman", "box"})
        raise ValueError(f"Unknown window {name!r}; expected one of {valid}")

    if key in {"box", "rect", "rectangular"}:
        return np.ones(length, dtype=np.float64)

    fn = _WINDOW_FUNCTIONS[key]
    if periodic:
        # numpy window functions are symmetric; extending by one sample and
        # dropping the final sample yields the periodic (DFT-even) version.
        return fn(length + 1)[:-1].astype(np.float64, copy=False)
    return fn(length).astype(np.float64, copy=False)


def frame_signal(
    samples: np.ndarray,
    frame_length: int,
    hop_length: int,
    center: bool = True,
    pad_mode: PadMode = "constant",
) -> np.ndarray:
    """Slice a 1-D signal into overlapping frames (zero-copy stride view).

    Args:
        samples: Input 1-D signal of shape ``(N,)``.
        frame_length: Samples per frame (window size).
        hop_length: Samples between consecutive frame starts.
        center: Pad the signal by ``frame_length // 2`` on both ends so
            frame ``k`` is centered at sample ``k * hop_length``
            (matches librosa's convention).
        pad_mode: NumPy ``pad`` mode used when ``center=True``.

    Returns:
        2-D float64 array of shape ``(n_frames, frame_length)``.
    """
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("frame_signal expects a 1-D signal.")
    if frame_length <= 0:
        raise ValueError("frame_length must be positive.")
    if hop_length <= 0:
        raise ValueError("hop_length must be positive.")
    if arr.size == 0:
        return np.empty((0, frame_length), dtype=np.float64)

    signal = arr
    if center:
        pad = frame_length // 2
        signal = np.pad(signal, pad, mode=pad_mode)

    if len(signal) < frame_length:
        return np.empty((0, frame_length), dtype=np.float64)

    n_frames = 1 + (len(signal) - frame_length) // hop_length
    stride = signal.strides[0]
    return np.lib.stride_tricks.as_strided(
        signal,
        shape=(n_frames, frame_length),
        strides=(hop_length * stride, stride),
        writeable=False,
    )


def frame_times(
    n_frames: int,
    sample_rate: int,
    hop_length: int,
    frame_length: int | None = None,
    center: bool = True,
) -> np.ndarray:
    """Return frame center timestamps in seconds for ``n_frames`` frames.

    Args:
        n_frames: Number of STFT frames.
        sample_rate: Sample rate in Hz.
        hop_length: Step size between consecutive frames in samples.
        frame_length: Window length in samples (used to offset uncentered frames
            to their center sample).
        center: Whether framing used centered padding.

    Returns:
        1-D float64 array of shape ``(n_frames,)`` in seconds.
    """
    if n_frames < 0:
        raise ValueError("n_frames must be non-negative.")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    if hop_length <= 0:
        raise ValueError("hop_length must be positive.")
    if n_frames == 0:
        return np.empty(0, dtype=np.float64)

    indices = np.arange(n_frames, dtype=np.float64) * hop_length
    if not center and frame_length is not None:
        indices = indices + (frame_length // 2)
    return indices / float(sample_rate)


__all__ = ["frame_signal", "frame_times", "make_window"]
