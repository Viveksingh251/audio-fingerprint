"""Signal processing: windows, STFT, spectrogram generation, and visualization."""

from __future__ import annotations

from .spectrogram import (
    SpectrogramResult,
    compute_spectrogram,
    magnitude_to_db,
    power_to_db,
    spectrogram,
    spectrogram_frames_per_second,
    spectrogram_from_file,
    spectrogram_hz_per_bin,
)
from .stft import STFTParams, frequencies, resolve_stft_params, stft, stft_complex, stft_magnitude
from .visualization import plot_spectrogram, plot_spectrum, plot_window_comparison
from .windows import frame_signal, frame_times, make_window

__all__ = [
    "STFTParams",
    "SpectrogramResult",
    "compute_spectrogram",
    "frame_signal",
    "frame_times",
    "frequencies",
    "magnitude_to_db",
    "make_window",
    "plot_spectrogram",
    "plot_spectrum",
    "plot_window_comparison",
    "power_to_db",
    "resolve_stft_params",
    "spectrogram",
    "spectrogram_frames_per_second",
    "spectrogram_from_file",
    "spectrogram_hz_per_bin",
    "stft",
    "stft_complex",
    "stft_magnitude",
]
