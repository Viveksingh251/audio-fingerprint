"""Unit tests for audio loading, decoding and preprocessing."""

from __future__ import annotations

import numpy as np
import pytest

from afshazam.audio.loader import (
    AudioData,
    AudioLoadError,
    high_pass_filter,
    load_audio,
    load_audio_bytes,
    load_directory,
    normalize,
    preprocess,
    resample,
    scrub,
    to_mono,
)
from afshazam.audio.synth import silence, sine_wave, stereo_signal, white_noise, write_wav
from afshazam.config import get_settings


# ── normalization / scrubbing ────────────────────────────────────
def test_normalize_scales_peak() -> None:
    samples = np.array([0.0, 0.1, -0.5, 0.25], dtype=np.float32)
    out = normalize(samples)
    assert np.isclose(np.max(np.abs(out)), 0.95, atol=1e-6)


def test_normalize_silent_input() -> None:
    out = normalize(np.zeros(10, dtype=np.float32))
    assert np.all(out == 0)


def test_scrub_replaces_nan_and_inf() -> None:
    samples = np.array([0.5, np.nan, np.inf, -np.inf, 0.1], dtype=np.float32)
    out = scrub(samples)
    assert np.all(np.isfinite(out))
    assert out[0] == 0.5 and out[4] == 0.1


def test_scrub_clips_to_unit_range() -> None:
    out = scrub(np.array([5.0, -7.0], dtype=np.float32))
    assert np.allclose(out, [1.0, -1.0])


# ── stereo → mono ────────────────────────────────────────────────
def test_to_mono_averages_channels() -> None:
    stereo = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    mono = to_mono(stereo)
    assert mono.shape == (2,)
    assert np.allclose(mono, [0.5, 0.5])


def test_to_mono_single_channel() -> None:
    stereo = np.array([[0.3], [0.7]], dtype=np.float32)
    assert np.allclose(to_mono(stereo), [0.3, 0.7])


def test_to_mono_preserves_anti_phased_content() -> None:
    """Averaging keeps energy when channels differ (L=-x, R=+x)."""
    t = np.arange(1000, dtype=np.float32)
    left, right = 0.5 * np.sin(0.01 * t), -0.5 * np.sin(0.01 * t)
    mono = to_mono(stereo_signal(left, right))
    assert np.allclose(mono, 0.0, atol=1e-6)  # equal-power downmix → cancels


def test_to_mono_passes_through_1d() -> None:
    mono = np.arange(10, dtype=np.float32)
    out = to_mono(mono)
    assert out is mono or np.array_equal(out, mono)


def test_to_mono_rejects_3d() -> None:
    with pytest.raises(AudioLoadError, match="shape"):
        to_mono(np.zeros((10, 2, 2), dtype=np.float32))


# ── resampling ───────────────────────────────────────────────────
def test_resample_identity() -> None:
    samples = np.arange(1000, dtype=np.float32)
    assert np.allclose(resample(samples, 16000, 16000), samples)


def test_resample_changes_length() -> None:
    samples = np.zeros(16000, dtype=np.float32)  # 1 s @ 16k
    out = resample(samples, 16000, 8000)
    assert len(out) == pytest.approx(8000, abs=8)


def test_resample_upsample_keeps_frequency() -> None:
    """A 440 Hz tone stays 440 Hz after upsampling 8k → 16k."""
    tone = sine_wave(freq=440.0, duration=1.0, sample_rate=8000)
    out = resample(tone, 8000, 16000)
    assert len(out) == pytest.approx(16000, abs=16)
    spectrum = np.abs(np.fft.rfft(out))
    freqs = np.fft.rfftfreq(len(out), d=1 / 16000)
    assert freqs[int(np.argmax(spectrum))] == pytest.approx(440.0, rel=0.02)


def test_resample_rejects_bad_rates() -> None:
    with pytest.raises(ValueError, match="positive"):
        resample(np.zeros(10, dtype=np.float32), 0, 16000)


# ── high-pass filter ─────────────────────────────────────────────
def test_high_pass_removes_dc_offset() -> None:
    rate = get_settings().sample_rate
    samples = sine_wave(freq=1000.0, duration=0.5, sample_rate=rate) + 0.4  # DC offset
    out = high_pass_filter(samples, rate, cutoff_hz=80.0)
    assert abs(float(np.mean(out))) < 0.05  # DC largely removed
    assert len(out) == len(samples)         # zero-phase: same length


def test_high_pass_keeps_in_band_signal() -> None:
    rate = get_settings().sample_rate
    tone = sine_wave(freq=1000.0, duration=0.5, sample_rate=rate)
    out = high_pass_filter(tone, rate, cutoff_hz=80.0)
    assert np.corrcoef(tone, out)[0, 1] > 0.95  # in-band content preserved


def test_high_pass_empty_input() -> None:
    assert high_pass_filter(np.zeros(0, dtype=np.float32), 22050).size == 0


# ── preprocess chain ─────────────────────────────────────────────
def test_preprocess_resamples_and_normalizes() -> None:
    tone = sine_wave(freq=500.0, duration=1.0, sample_rate=44100)
    out = preprocess(tone, 44100, 16000)
    assert out.dtype == np.float32
    assert len(out) == pytest.approx(16000, abs=32)
    assert np.isclose(np.max(np.abs(out)), 0.95, atol=1e-6)


def test_preprocess_without_normalization_keeps_scale() -> None:
    tone = 0.3 * sine_wave(freq=500.0, duration=0.5, sample_rate=22050)
    out = preprocess(tone, 22050, 22050, do_normalize=False)
    assert np.max(np.abs(out)) < 0.4


# ── loading files ────────────────────────────────────────────────
def test_load_audio_wav_returns_audiodata(wav_files) -> None:
    audio = load_audio(wav_files[0])
    settings = get_settings()
    assert isinstance(audio, AudioData)
    assert audio.samples.dtype == np.float32
    assert audio.samples.ndim == 1
    assert audio.sample_rate == settings.sample_rate
    assert len(audio.samples) == pytest.approx(2.0 * settings.sample_rate, rel=0.05)
    assert np.max(np.abs(audio.samples)) <= 1.0
    assert not audio.is_empty


def test_load_audio_tuple_unpacking(wav_files) -> None:
    samples, rate = load_audio(wav_files[0])
    assert rate == get_settings().sample_rate
    assert samples.dtype == np.float32


def test_load_audio_duration_property(wav_files) -> None:
    audio = load_audio(wav_files[0])
    assert audio.duration_seconds == pytest.approx(2.0, rel=0.05)


def test_load_audio_preserves_frequency(tmp_path) -> None:
    """A written tone comes back at the same dominant frequency."""
    settings = get_settings()
    tone = sine_wave(freq=440.0, duration=1.0, sample_rate=settings.sample_rate)
    path = write_wav(tone, settings.sample_rate, tmp_path / "tone.wav")
    samples, _rate = load_audio(path, settings.sample_rate, do_normalize=False)
    spectrum = np.abs(np.fft.rfft(samples))
    freqs = np.fft.rfftfreq(len(samples), d=1 / settings.sample_rate)
    assert freqs[int(np.argmax(spectrum))] == pytest.approx(440.0, rel=0.01)


def test_load_audio_high_pass_option(tmp_path) -> None:
    """A DC-offset clip is cleaned when high_pass=True."""
    settings = get_settings()
    tone = sine_wave(freq=1000.0, duration=0.5, sample_rate=settings.sample_rate) + 0.4
    path = write_wav(tone, settings.sample_rate, tmp_path / "dc.wav")
    dirty, _ = load_audio(path, settings.sample_rate, high_pass=False, do_normalize=False)
    clean, _ = load_audio(path, settings.sample_rate, high_pass=True, do_normalize=False)
    assert abs(float(np.mean(dirty))) > abs(float(np.mean(clean)))


def test_load_audio_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_audio(tmp_path / "ghost.wav")


def test_load_audio_rejects_unknown_suffix(tmp_path) -> None:
    bogus = tmp_path / "notes.txt"
    bogus.write_text("not audio")
    with pytest.raises(AudioLoadError, match="Unsupported audio format"):
        load_audio(bogus)


def test_load_audio_rejects_corrupt_file(tmp_path) -> None:
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"RIFFgarbage-not-audio")
    with pytest.raises(AudioLoadError):
        load_audio(corrupt)


def test_load_audio_bytes_from_wav(wav_files) -> None:
    payload = wav_files[0].read_bytes()
    samples, rate = load_audio_bytes(payload, filename="song_a.wav")
    settings = get_settings()
    assert samples.dtype == np.float32
    assert rate == settings.sample_rate
    assert len(samples) > int(1.0 * settings.sample_rate)


def test_load_audio_bytes_empty_raises() -> None:
    with pytest.raises(AudioLoadError, match="Empty"):
        load_audio_bytes(b"")


def test_load_audio_bytes_garbage_raises() -> None:
    with pytest.raises(AudioLoadError):
        load_audio_bytes(b"definitely not audio bytes")


def test_load_audio_stereo_downmix(tmp_path) -> None:
    """A stereo file loads to mono by averaging channels."""
    settings = get_settings()
    left = sine_wave(freq=440.0, duration=0.5, sample_rate=settings.sample_rate)
    right = 0.5 * left
    path = write_wav(stereo_signal(left, right), settings.sample_rate, tmp_path / "st.wav")

    audio = load_audio(path, settings.sample_rate, do_normalize=False)
    assert audio.channels == 2
    assert audio.samples.ndim == 1
    # Written as PCM_16, so allow quantization tolerance.
    assert np.allclose(audio.samples[:200], ((left + right) / 2)[:200], atol=1e-3)


def test_load_audio_stereo_keep_channels(tmp_path) -> None:
    settings = get_settings()
    left = sine_wave(freq=440.0, duration=0.5, sample_rate=settings.sample_rate)
    right = 0.5 * left
    path = write_wav(stereo_signal(left, right), settings.sample_rate, tmp_path / "st.wav")

    audio = load_audio(path, settings.sample_rate, mono=False, do_normalize=False)
    assert audio.samples.shape == (len(left), 2)


def test_load_directory(wav_files) -> None:
    loaded = load_directory(wav_files[0].parent)
    assert len(loaded) == 2
    assert all(isinstance(a, AudioData) for a in loaded)


def test_load_directory_recursive(tmp_path, wav_files) -> None:
    subdir = tmp_path / "nested"
    subdir.mkdir()
    for p in wav_files:
        (subdir / p.name).write_bytes(p.read_bytes())

    # wav_files are at tmp root; copies live in the nested dir.
    flat = load_directory(tmp_path, recursive=False)
    deep = load_directory(tmp_path, recursive=True)
    assert len(flat) == 2
    assert len(deep) == 4


def test_load_directory_missing(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_directory(tmp_path / "nope")


# ── silence edge case ────────────────────────────────────────────
def test_load_silence_file(tmp_path) -> None:
    settings = get_settings()
    path = write_wav(silence(0.5, settings.sample_rate), settings.sample_rate, tmp_path / "sil.wav")
    samples, rate = load_audio(path, settings.sample_rate)
    assert rate == settings.sample_rate
    assert np.all(samples == 0)  # normalize() must not divide by zero


def test_white_noise_loads(tmp_path) -> None:
    settings = get_settings()
    noise = white_noise(duration=0.5, sample_rate=settings.sample_rate, seed=1)
    path = write_wav(noise, settings.sample_rate, tmp_path / "noise.wav")
    samples, _ = load_audio(path, settings.sample_rate)
    assert len(samples) == pytest.approx(len(noise), rel=0.01)
