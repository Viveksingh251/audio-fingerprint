"""Unit tests for the signal package (windows, STFT, spectrogram, visualization)."""

from __future__ import annotations

import builtins
import sys

import numpy as np
import pytest

from afshazam.audio.synth import sine_mix, sine_wave
from afshazam.config import get_settings
from afshazam.signal import (
    SpectrogramResult,
    compute_spectrogram,
    frame_signal,
    frame_times,
    frequencies,
    magnitude_to_db,
    make_window,
    plot_spectrogram,
    plot_spectrum,
    plot_window_comparison,
    power_to_db,
    spectrogram,
    spectrogram_frames_per_second,
    spectrogram_hz_per_bin,
    stft,
    stft_complex,
    stft_magnitude,
)


# ── windows & spectral leakage ───────────────────────────────────
def test_hamming_window_default_properties() -> None:
    w = make_window("hamming", 64)
    assert w.shape == (64,)
    assert w.dtype == np.float64
    assert np.isclose(w[0], 0.08, atol=1e-4)  # Hamming endpoints are ~0.08, never 0
    assert np.isclose(w[32], 1.0, atol=1e-6)


def test_hann_window_periodic() -> None:
    w = make_window("hann", 64)
    assert w.shape == (64,)
    assert np.isclose(w[0], 0.0)          # periodic hann starts at 0
    assert np.isclose(w[32], w.max())     # symmetric peak


def test_window_symmetric_vs_periodic_and_aliases() -> None:
    sym = make_window("hamming", 64, periodic=False)
    per = make_window("hamming", 64, periodic=True)
    assert np.isclose(sym[0], sym[-1])
    assert not np.allclose(sym, per)
    assert np.allclose(make_window("box", 16), make_window("rectangular", 16))
    assert make_window("blackman", 32).shape == (32,)


def test_unknown_window_raises() -> None:
    with pytest.raises(ValueError, match="Unknown window"):
        make_window("kaiser-fantasy", 64)
    with pytest.raises(ValueError, match="positive"):
        make_window("hamming", 0)


def test_hamming_reduces_spectral_leakage_vs_box() -> None:
    """For a non-bin-centered sine wave, Hamming suppresses side lobes vs box."""
    sample_rate = 16000
    n_fft = 1024
    # Choose frequency halfway between two DFT bins (worst-case spectral leakage).
    freq = 50.5 * (sample_rate / n_fft)
    tone = sine_wave(freq=freq, duration=0.25, sample_rate=sample_rate)

    box_spec, _, freqs = compute_spectrogram(
        tone, sample_rate, n_fft=n_fft, window_size=n_fft, hop_length=256,
        window="box", to_db=True, floor_db=-120.0, center=False,
    )
    hamming_spec, _, _ = compute_spectrogram(
        tone, sample_rate, n_fft=n_fft, window_size=n_fft, hop_length=256,
        window="hamming", to_db=True, floor_db=-120.0, center=False,
    )

    # Measure side-lobe floor far from the main lobe (bins >= 15 bins away).
    far_mask = np.abs(freqs - freq) > 15 * (sample_rate / n_fft)
    box_sidelobe_max = float(box_spec[0, far_mask].max())
    hamming_sidelobe_max = float(hamming_spec[0, far_mask].max())
    assert hamming_sidelobe_max < box_sidelobe_max - 15.0


# ── framing & time axes ──────────────────────────────────────────
def test_frame_signal_shapes() -> None:
    samples = np.arange(1000, dtype=np.float64)
    frames = frame_signal(samples, frame_length=64, hop_length=32, center=False)
    assert frames.shape[1] == 64
    assert frames.shape[0] == 1 + (1000 - 64) // 32
    assert np.allclose(frames[1, :4], samples[32:36])


def test_frame_signal_short_and_empty_inputs() -> None:
    assert frame_signal(np.array([], dtype=np.float64), 64, 32).shape == (0, 64)
    assert frame_signal(np.ones(10), frame_length=64, hop_length=16, center=False).shape == (0, 64)
    with pytest.raises(ValueError, match="1-D"):
        frame_signal(np.zeros((4, 4)), 4, 2)
    with pytest.raises(ValueError, match="hop_length"):
        frame_signal(np.ones(100), 16, 0)
    with pytest.raises(ValueError, match="frame_length"):
        frame_signal(np.ones(100), 0, 16)


def test_frame_times_spacing() -> None:
    times_centered = frame_times(4, sample_rate=16000, hop_length=160, frame_length=400, center=True)
    assert np.allclose(times_centered, [0.0, 0.01, 0.02, 0.03])
    times_uncentered = frame_times(3, sample_rate=16000, hop_length=160, frame_length=400, center=False)
    assert np.allclose(times_uncentered, [200 / 16000, 360 / 16000, 520 / 16000])


# ── stft ─────────────────────────────────────────────────────────
def test_stft_returns_frames_by_bins_and_axes() -> None:
    sample_rate = 16000
    tone = sine_wave(freq=1000.0, duration=0.5, sample_rate=sample_rate)
    matrix, times, freqs = stft(
        tone, sample_rate, n_fft=1024, window_size=512, hop_length=256, window="hamming",
    )
    assert np.iscomplexobj(matrix)
    assert matrix.ndim == 2
    assert matrix.shape == (times.shape[0], freqs.shape[0])
    assert freqs.shape == (1024 // 2 + 1,)
    assert freqs[0] == 0.0
    assert freqs[-1] == pytest.approx(sample_rate / 2.0)
    assert np.allclose(np.diff(times), 256 / sample_rate)


def test_stft_of_sine_peaks_at_correct_bin(sine_440) -> None:
    magnitude, freqs = stft_magnitude(sine_440)
    assert magnitude.shape[0] == freqs.shape[0]
    assert magnitude.shape[1] > 0

    peak_bin = int(np.argmax(magnitude.mean(axis=1)))
    assert freqs[peak_bin] == pytest.approx(440.0, rel=0.05)


def test_stft_roundtrip_power(sine_440) -> None:
    """Parseval-ish sanity: complex STFT magnitude matches magnitude STFT."""
    magnitude, _ = stft_magnitude(sine_440)
    complex_spec = stft_complex(sine_440)
    assert np.allclose(np.abs(complex_spec), magnitude, atol=1e-6)


def test_stft_validates_window_and_fft_sizes() -> None:
    tone = np.zeros(1024, dtype=np.float32)
    with pytest.raises(ValueError, match="window_size"):
        stft(tone, 16000, n_fft=512, window_size=1024)
    assert frequencies(16000, n_fft=512).shape == (257,)


# ── spectrogram pipeline & pure sine bin accuracy ────────────────
@pytest.mark.parametrize("bin_index", [16, 45, 120, 250])
@pytest.mark.parametrize("window", ["hamming", "hann", "blackman", "box"])
def test_pure_sine_bin_centered_peaks_exact_bin(bin_index: int, window: str) -> None:
    """A pure sine at exact bin frequency k * sr / n_fft must peak at bin k."""
    sample_rate = 16000
    n_fft = 1024
    freq = bin_index * (sample_rate / n_fft)
    tone = sine_wave(freq=freq, duration=0.5, sample_rate=sample_rate)

    result = compute_spectrogram(
        tone,
        sample_rate,
        n_fft=n_fft,
        window_size=n_fft,
        hop_length=256,
        window=window,
        power=False,
        to_db=False,
        center=False,
    )
    assert isinstance(result, SpectrogramResult)
    assert result.values.shape == (result.times.size, result.frequencies.size)
    assert result.frequencies[bin_index] == pytest.approx(freq)

    # Every frame must identify the exact bin_index as the peak.
    frame_peaks = np.argmax(result.values, axis=1)
    assert np.all(frame_peaks == bin_index)


@pytest.mark.parametrize(
    ("freq_hz", "n_fft", "window_size", "hop_length", "power", "to_db"),
    [
        (440.0, 4096, 4096, 512, False, False),
        (1000.0, 2048, 1024, 256, True, False),
        (2500.0, 2048, 2048, 512, False, True),
        (3520.0, 4096, 2048, 512, True, True),
    ],
)
def test_pure_sine_arbitrary_freq_peaks_nearest_bin(
    freq_hz: float,
    n_fft: int,
    window_size: int,
    hop_length: int,
    power: bool,
    to_db: bool,
) -> None:
    sample_rate = 22050
    tone = sine_wave(freq=freq_hz, duration=0.75, sample_rate=sample_rate)
    spec, times, freqs = compute_spectrogram(
        tone,
        sample_rate,
        n_fft=n_fft,
        window_size=window_size,
        hop_length=hop_length,
        window="hamming",
        power=power,
        to_db=to_db,
    )

    assert spec.shape == (times.shape[0], freqs.shape[0])
    assert freqs.shape[0] == n_fft // 2 + 1
    expected_bin = round(freq_hz * n_fft / sample_rate)

    # Interior frames (unaffected by center zero-padding edges) peak at expected_bin.
    interior_peaks = np.argmax(spec[2:-2], axis=1)
    assert np.all(interior_peaks == expected_bin)
    assert freqs[expected_bin] == pytest.approx(freq_hz, abs=sample_rate / n_fft)


def test_multi_tone_sine_mix_peaks_at_both_bins() -> None:
    sample_rate = 16000
    n_fft = 2048
    f1, f2 = 440.0, 1760.0
    signal = sine_mix([f1, f2], duration=0.5, sample_rate=sample_rate)

    spec, _, freqs = compute_spectrogram(
        signal, sample_rate, n_fft=n_fft, window_size=n_fft, hop_length=512, window="hamming",
    )
    mean_spectrum = spec.mean(axis=0)
    bin1 = round(f1 * n_fft / sample_rate)
    bin2 = round(f2 * n_fft / sample_rate)

    # Both target bins are prominent local maxima matching the input frequencies.
    assert mean_spectrum[bin1] > mean_spectrum[bin1 - 5] * 10
    assert mean_spectrum[bin2] > mean_spectrum[bin2 - 5] * 10
    assert freqs[bin1] == pytest.approx(f1, abs=sample_rate / n_fft)
    assert freqs[bin2] == pytest.approx(f2, abs=sample_rate / n_fft)


def test_power_vs_magnitude_and_db_equivalence() -> None:
    sample_rate = 16000
    tone = sine_wave(freq=800.0, duration=0.4, sample_rate=sample_rate)

    mag = compute_spectrogram(tone, sample_rate, n_fft=1024, hop_length=256, power=False, to_db=False)
    pwr = compute_spectrogram(tone, sample_rate, n_fft=1024, hop_length=256, power=True, to_db=False)
    assert np.allclose(pwr.values, mag.values ** 2)

    mag_db = compute_spectrogram(
        tone, sample_rate, n_fft=1024, hop_length=256, power=False, to_db=True, floor_db=-80.0,
    )
    pwr_db = compute_spectrogram(
        tone, sample_rate, n_fft=1024, hop_length=256, power=True, to_db=True, floor_db=-80.0,
    )
    assert np.allclose(mag_db.values, pwr_db.values, atol=1e-6)
    assert mag_db.values.max() == pytest.approx(0.0, abs=1e-6)
    assert mag_db.values.min() >= -80.0 - 1e-6


def test_compute_spectrogram_empty_signal() -> None:
    res = compute_spectrogram(np.array([], dtype=np.float32), 16000, n_fft=512, hop_length=128, to_db=True)
    assert res.values.shape == (0, 257)
    assert res.times.shape == (0,)
    assert res.frequencies.shape == (257,)


def test_spectrogram_db_floor(sine_440) -> None:
    settings = get_settings()
    s_db, _ = spectrogram(sine_440)
    assert s_db.min() >= settings.peak_threshold_db - 1e-6


def test_magnitude_and_power_to_db_monotonic() -> None:
    magnitude = np.array([[1.0, 10.0, 100.0]])
    db = magnitude_to_db(magnitude, floor_db=-100.0)  # low floor so nothing clips
    assert np.all(np.diff(db[0]) > 0)
    p_db = power_to_db(magnitude ** 2, floor_db=-100.0)
    assert np.allclose(db, p_db)


def test_resolutions() -> None:
    settings = get_settings()
    assert spectrogram_frames_per_second() == pytest.approx(
        settings.sample_rate / settings.hop_length)
    assert spectrogram_hz_per_bin() == pytest.approx(
        settings.sample_rate / settings.n_fft)


# ── visualization helpers (optional matplotlib) ──────────────────
def test_visualization_helpers_render_and_save(tmp_path) -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    tone = sine_wave(freq=1000.0, duration=0.4, sample_rate=16000)
    res = compute_spectrogram(
        tone, 16000, n_fft=1024, hop_length=256, window="hamming", to_db=True,
    )

    spec_png = tmp_path / "spec.png"
    fig, ax = plot_spectrogram(res, max_freq_hz=4000.0, save_path=spec_png)
    assert spec_png.exists() and spec_png.stat().st_size > 0
    assert ax.get_xlabel() == "Time (s)"
    assert ax.get_ylabel() == "Frequency (Hz)"
    plt.close(fig)

    # Also accepts raw (2D array, times, freqs) and single-frame fallback.
    fig2, ax2 = plot_spectrogram(res.values[:1], colorbar=False)
    assert ax2.get_xlabel() == "Time (frames)"
    plt.close(fig2)

    fig3, ax3 = plot_spectrum(res.frequencies, np.mean(np.abs(res.values), axis=0), db_scale=True, max_freq_hz=4000.0)
    assert ax3.get_ylabel() == "Magnitude (dB)"
    plt.close(fig3)

    fig4, (ax_t, ax_f) = plot_window_comparison(length=128, n_fft=512)
    assert ax_t.get_title() == "Time-Domain Windows"
    assert "Leakage" in ax_f.get_title()
    plt.close(fig4)


def test_visualization_raises_helpful_error_without_matplotlib(monkeypatch) -> None:
    real_import = builtins.__import__

    def _block_matplotlib(name, *args, **kwargs):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("No module named 'matplotlib'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "matplotlib", raising=False)
    monkeypatch.delitem(sys.modules, "matplotlib.pyplot", raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_matplotlib)

    with pytest.raises(ImportError, match="matplotlib is required"):
        plot_spectrogram(np.ones((4, 8)))
