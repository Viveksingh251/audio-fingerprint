"""Optional matplotlib visualization helpers for spectrogram development.

``matplotlib`` is imported lazily inside each helper so the core signal
processing package remains usable in headless or minimal environments where
``matplotlib`` is not installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .spectrogram import SpectrogramResult, magnitude_to_db
from .windows import make_window

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def _import_pyplot():
    """Import ``matplotlib.pyplot`` lazily with a helpful error message."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - exercised via monkeypatch test
        raise ImportError(
            "matplotlib is required for visualization helpers; install it with "
            "`pip install matplotlib`."
        ) from exc
    return plt


def _resolve_colorbar_label(spec: SpectrogramResult | np.ndarray, label: str | None) -> str:
    if label is not None:
        return label
    if isinstance(spec, SpectrogramResult):
        kind = "Power" if spec.power else "Magnitude"
        return f"{kind} (dB)" if spec.db_scale else kind
    return "Magnitude"


def _finalize_figure(fig: Figure, save_path: str | Path | None, show: bool, plt) -> None:
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    if show:
        plt.show()


def plot_spectrogram(
    spec: SpectrogramResult | np.ndarray,
    times: np.ndarray | None = None,
    frequencies: np.ndarray | None = None,
    *,
    ax: Axes | None = None,
    title: str = "Spectrogram",
    cmap: str = "magma",
    colorbar: bool = True,
    colorbar_label: str | None = None,
    max_freq_hz: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> tuple[Figure, Axes]:
    """Plot a 2-D ``(n_frames, n_freq_bins)`` spectrogram with time/frequency axes.

    Args:
        spec: Either a :class:`SpectrogramResult` or a 2-D NumPy array of shape
            ``(n_frames, n_freq_bins)``.
        times: Optional 1-D time axis in seconds (taken from ``spec`` when a
            :class:`SpectrogramResult` is passed).
        frequencies: Optional 1-D frequency axis in Hz (taken from ``spec`` when
            a :class:`SpectrogramResult` is passed).
        ax: Optional existing matplotlib ``Axes`` to draw onto.
        title: Plot title.
        cmap: Matplotlib colormap name.
        colorbar: Whether to attach a colorbar.
        colorbar_label: Custom colorbar label (auto-inferred for
            :class:`SpectrogramResult`).
        max_freq_hz: Optional upper frequency limit in Hz for the y-axis.
        vmin: Optional color scale lower bound.
        vmax: Optional color scale upper bound.
        save_path: If provided, save the rendered figure to this path.
        show: If ``True``, call ``plt.show()``.

    Returns:
        ``(fig, ax)`` tuple.
    """
    plt = _import_pyplot()

    t_axis: np.ndarray | None
    f_axis: np.ndarray | None
    if isinstance(spec, SpectrogramResult):
        values = np.asarray(spec.values, dtype=np.float64)
        t_axis = spec.times if times is None else np.asarray(times, dtype=np.float64)
        f_axis = spec.frequencies if frequencies is None else np.asarray(frequencies, dtype=np.float64)
    else:
        values = np.asarray(spec, dtype=np.float64)
        t_axis = None if times is None else np.asarray(times, dtype=np.float64)
        f_axis = None if frequencies is None else np.asarray(frequencies, dtype=np.float64)

    if values.ndim != 2:
        raise ValueError(f"Expected a 2-D spectrogram (frames, freq_bins), got shape {values.shape}")
    if values.size == 0:
        raise ValueError("Cannot plot an empty spectrogram.")
    if t_axis is not None and t_axis.shape != (values.shape[0],):
        raise ValueError(
            f"times length ({t_axis.shape}) must match n_frames ({values.shape[0]})"
        )
    if f_axis is not None and f_axis.shape != (values.shape[1],):
        raise ValueError(
            f"frequencies length ({f_axis.shape}) must match n_freq_bins ({values.shape[1]})"
        )

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    else:
        fig = ax.figure

    # Transpose to (n_freq_bins, n_frames) so frequency is vertical and time is horizontal.
    z = values.T
    if t_axis is not None and f_axis is not None and t_axis.size >= 2 and f_axis.size >= 2:
        artist = ax.pcolormesh(t_axis, f_axis, z, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    else:
        artist = ax.imshow(z, aspect="auto", origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)

    ax.set_xlabel("Time (s)" if t_axis is not None else "Time (frames)")
    ax.set_ylabel("Frequency (Hz)" if f_axis is not None else "Frequency (bins)")
    ax.set_title(title)

    if max_freq_hz is not None and f_axis is not None:
        ax.set_ylim(0.0, min(float(max_freq_hz), float(f_axis[-1])))

    if colorbar:
        fig.colorbar(artist, ax=ax, label=_resolve_colorbar_label(spec, colorbar_label))

    _finalize_figure(fig, save_path, show, plt)
    return fig, ax


def plot_spectrum(
    frequencies: np.ndarray,
    magnitudes: np.ndarray,
    *,
    ax: Axes | None = None,
    title: str = "Frequency Spectrum",
    db_scale: bool = False,
    floor_db: float | None = -80.0,
    max_freq_hz: float | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> tuple[Figure, Axes]:
    """Plot a 1-D frequency spectrum (useful for inspecting single-frame leakage).

    Args:
        frequencies: 1-D frequency axis in Hz.
        magnitudes: 1-D linear magnitude values.
        ax: Optional existing matplotlib ``Axes``.
        title: Plot title.
        db_scale: Convert ``magnitudes`` to relative dB before plotting.
        floor_db: dB floor when ``db_scale=True``.
        max_freq_hz: Optional upper frequency limit in Hz.
        save_path: Optional output image path.
        show: Whether to call ``plt.show()``.

    Returns:
        ``(fig, ax)`` tuple.
    """
    plt = _import_pyplot()

    freqs = np.asarray(frequencies, dtype=np.float64)
    mags = np.asarray(magnitudes, dtype=np.float64)
    if freqs.ndim != 1 or mags.ndim != 1 or freqs.shape != mags.shape:
        raise ValueError("frequencies and magnitudes must be 1-D arrays of equal length.")

    y = magnitude_to_db(mags, floor_db=floor_db) if db_scale else mags
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 3.5))
    else:
        fig = ax.figure

    ax.plot(freqs, y)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)" if db_scale else "Magnitude")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if max_freq_hz is not None and freqs.size > 0:
        ax.set_xlim(0.0, min(float(max_freq_hz), float(freqs[-1])))

    _finalize_figure(fig, save_path, show, plt)
    return fig, ax


def plot_window_comparison(
    length: int = 256,
    windows: Sequence[str] = ("box", "hann", "hamming", "blackman"),
    *,
    n_fft: int = 2048,
    save_path: str | Path | None = None,
    show: bool = False,
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Compare window shapes in time and spectral leakage (side lobes) in frequency.

    Args:
        length: Window length in samples.
        windows: Sequence of window names supported by :func:`make_window`.
        n_fft: Zero-padded FFT size for smooth main-lobe / side-lobe curves.
        save_path: Optional output image path.
        show: Whether to call ``plt.show()``.

    Returns:
        ``(fig, (ax_time, ax_freq))``.
    """
    plt = _import_pyplot()
    if n_fft < length:
        raise ValueError(f"n_fft ({n_fft}) must be >= length ({length})")

    fig, (ax_time, ax_freq) = plt.subplots(1, 2, figsize=(11, 4))
    norm_freqs = np.fft.rfftfreq(n_fft, d=1.0)

    for name in windows:
        w = make_window(name, length)
        ax_time.plot(w, label=name)
        spectrum = np.abs(np.fft.rfft(w, n=n_fft))
        db = magnitude_to_db(spectrum, floor_db=-100.0)
        ax_freq.plot(norm_freqs, db, label=name)

    ax_time.set_title("Time-Domain Windows")
    ax_time.set_xlabel("Sample")
    ax_time.set_ylabel("Amplitude")
    ax_time.grid(True, alpha=0.3)
    ax_time.legend()

    ax_freq.set_title("Frequency Response (Spectral Leakage)")
    ax_freq.set_xlabel("Normalized Frequency (cycles/sample)")
    ax_freq.set_ylabel("Magnitude (dB)")
    ax_freq.set_xlim(0.0, 0.15)
    ax_freq.set_ylim(-100.0, 5.0)
    ax_freq.grid(True, alpha=0.3)
    ax_freq.legend()

    _finalize_figure(fig, save_path, show, plt)
    return fig, (ax_time, ax_freq)


__all__ = ["plot_spectrogram", "plot_spectrum", "plot_window_comparison"]
