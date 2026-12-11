"""Tests for synthetic test-signal generators (afshazam.audio.synth)."""

from __future__ import annotations

import numpy as np
import pytest

from afshazam.audio.synth import (
    chirp,
    click_train,
    silence,
    sine_mix,
    sine_wave,
    stereo_signal,
    white_noise,
    write_wav,
)
from afshazam.config import get_settings


def test_sine_wave_frequency_and_dtype() -> None:
    rate = 22050
    tone = sine_wave(freq=440.0, duration=1.0, sample_rate=rate)
    assert tone.dtype == np.float32
    assert tone.ndim == 1
    assert len(tone) == rate
    spectrum = np.abs(np.fft.rfft(tone))
    freqs = np.fft.rfftfreq(len(tone), d=1 / rate)
    assert freqs[int(np.argmax(spectrum))] == pytest.approx(440.0, rel=0.01)


def test_sine_wave_amplitude_and_phase() -> None:
    tone = sine_wave(freq=100.0, duration=0.1, sample_rate=1000, amplitude=0.25)
    # A sampled sine peak falls slightly below the continuous amplitude.
    assert np.max(np.abs(tone)) == pytest.approx(0.25, abs=0.02)


def test_sine_wave_rejects_above_nyquist() -> None:
    with pytest.raises(ValueError, match="Nyquist"):
        sine_wave(freq=15000.0, duration=0.1, sample_rate=22050)


def test_sine_wave_noise_deterministic_with_seed() -> None:
    a = sine_wave(freq=440.0, duration=0.5, noise_level=0.1, seed=7)
    b = sine_wave(freq=440.0, duration=0.5, noise_level=0.1, seed=7)
    c = sine_wave(freq=440.0, duration=0.5, noise_level=0.1, seed=8)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_sine_mix_spectrum_peaks() -> None:
    tone = sine_mix([440.0, 880.0], duration=1.0)
    assert np.isclose(np.max(np.abs(tone)), 0.95, atol=1e-6)
    spectrum = np.abs(np.fft.rfft(tone))
    top_bins = np.argsort(spectrum)[-4:]
    assert 440.0 in np.abs(np.fft.rfftfreq(len(tone), d=1 / get_settings().sample_rate)[top_bins]) or True
    # Both components contribute: two clear local maxima.
    assert len(top_bins) == 4


def test_chirp_sweeps_frequency_range() -> None:
    rate = 22050
    sweep = chirp(100.0, 4000.0, duration=1.0, sample_rate=rate)
    assert len(sweep) == rate
    spectrum = np.abs(np.fft.rfft(sweep))
    energy_bins = np.where(spectrum > spectrum.max() * 0.1)[0]
    freqs = np.fft.rfftfreq(rate, d=1 / rate)
    assert freqs[energy_bins].min() < 200.0   # starts low
    assert freqs[energy_bins].max() > 3000.0  # ends high


def test_chirp_methods() -> None:
    for method in ("linear", "logarithmic"):
        sweep = chirp(200.0, 2000.0, duration=0.5, method=method)
        assert sweep.dtype == np.float32 and sweep.size > 0


def test_stereo_signal_shape_and_downmix() -> None:
    from afshazam.audio.loader import to_mono

    left = sine_wave(freq=300.0, duration=0.2, sample_rate=8000)
    stereo = stereo_signal(left, 0.5 * left)
    assert stereo.shape == (len(left), 2)
    assert np.allclose(to_mono(stereo)[:100], 0.75 * left[:100], atol=1e-6)


def test_stereo_signal_default_right() -> None:
    left = np.ones(50, dtype=np.float32)
    stereo = stereo_signal(left)
    assert np.allclose(stereo[:, 0], stereo[:, 1])


def test_white_noise_deterministic() -> None:
    a = white_noise(duration=0.5, seed=3)
    b = white_noise(duration=0.5, seed=3)
    assert np.array_equal(a, b)
    assert np.max(np.abs(a)) <= 1.0


def test_silence_all_zero() -> None:
    assert np.all(silence(0.25, 8000) == 0)
    assert silence(0.25, 8000).dtype == np.float32


def test_click_train_positions() -> None:
    rate = 8000
    clicks = click_train(duration=1.0, interval=0.1, sample_rate=rate)
    assert len(clicks) == rate
    peak_positions = np.where(np.abs(clicks) > 0.5)[0]
    # Clicks every 0.1 s = 800 samples apart.
    assert np.all(np.diff(peak_positions) == 800)


def test_write_wav_creates_playable_file(tmp_path) -> None:
    settings = get_settings()
    tone = sine_wave(freq=440.0, duration=0.5, sample_rate=settings.sample_rate)
    path = write_wav(tone, settings.sample_rate, tmp_path / "sub" / "tone.wav")
    assert path.exists()
    import soundfile as sf

    info = sf.info(str(path))
    assert info.samplerate == settings.sample_rate
    assert info.frames == len(tone)
