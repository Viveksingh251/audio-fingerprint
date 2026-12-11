"""Unit tests: audio loading and preprocessing.

Covers mono downmixing, resampling, normalization, scrubbing, high-pass
filtering, file/bytes decoding, and every documented edge case (invalid
files, silence, very short clips).
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.unit

from afshazam.audio.loader import (
    AudioData,
    AudioLoadError,
    high_pass_filter,
    load_audio,
    load_audio_bytes,
    normalize,
    preprocess,
    resample,
    scrub,
    to_mono,
)
from afshazam.config import get_settings

# ── to_mono ──────────────────────────────────────────────────────────


class TestToMono:
    def test_1d_passthrough(self):
        x = np.array([0.5, -0.5], dtype=np.float32)
        np.testing.assert_array_equal(to_mono(x), x)

    def test_stereo_averaged(self):
        left = np.array([1.0, 1.0], dtype=np.float32)
        right = np.array([0.0, 0.0], dtype=np.float32)
        out = to_mono(np.column_stack([left, right]))
        np.testing.assert_allclose(out, [0.5, 0.5], atol=1e-6)

    def test_single_channel_2d(self):
        x = np.array([[0.3], [-0.3]], dtype=np.float32)
        np.testing.assert_array_equal(to_mono(x), np.array([0.3, -0.3], dtype=np.float32))

    def test_returns_float32(self):
        out = to_mono(np.ones((4, 2)))
        assert out.dtype == np.float32

    def test_3d_raises(self):
        with pytest.raises(AudioLoadError, match="1-D or 2-D"):
            to_mono(np.zeros((2, 2, 2)))


# ── resample ─────────────────────────────────────────────────────────


class TestResample:
    def test_same_rate_is_noop(self):
        x = np.linspace(-1, 1, 100, dtype=np.float32)
        out = resample(x, 22050, 22050)
        np.testing.assert_array_equal(out, x.astype(np.float32))

    def test_downsample_length(self):
        x = np.zeros(22050, dtype=np.float32)
        assert resample(x, 22050, 11025).size == 11025

    def test_upsample_length(self):
        x = np.zeros(1000, dtype=np.float32)
        assert resample(x, 8000, 16000).size == 2000

    def test_tone_preserved_after_resample(self):
        """A 440 Hz tone must stay at 440 Hz through 22050 -> 16000 Hz."""
        rate = 22050
        t = np.arange(rate) / rate
        tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        out = resample(tone, rate, 16000)
        assert out.size == 16000
        spectrum = np.abs(np.fft.rfft(out))
        peak_bin = int(np.argmax(spectrum))
        peak_freq = peak_bin * 16000 / out.size
        assert abs(peak_freq - 440.0) < 20.0, f"peak at {peak_freq:.1f} Hz, expected 440"

    def test_invalid_rates_raise(self):
        x = np.zeros(10, dtype=np.float32)
        with pytest.raises(ValueError, match="positive"):
            resample(x, 0, 16000)
        with pytest.raises(ValueError, match="positive"):
            resample(x, 22050, -5)


# ── normalize / scrub ────────────────────────────────────────────────


class TestNormalizeAndScrub:
    def test_normalize_peak(self):
        x = np.array([0.2, -0.4], dtype=np.float32)
        out = normalize(x, peak=0.95)
        assert np.isclose(np.max(np.abs(out)), 0.95, atol=1e-6)

    def test_normalize_silence_safe(self):
        out = normalize(np.zeros(10, dtype=np.float32))
        np.testing.assert_array_equal(out, np.zeros(10, dtype=np.float32))

    def test_normalize_empty(self):
        assert normalize(np.empty(0, dtype=np.float32)).size == 0

    def test_scrub_replaces_nan_inf(self):
        x = np.array([np.nan, np.inf, -np.inf, 0.5], dtype=np.float32)
        out = scrub(x)
        assert np.all(np.isfinite(out))
        np.testing.assert_allclose(out, [0.0, 1.0, -1.0, 0.5])


# ── high-pass ────────────────────────────────────────────────────────


class TestHighPass:
    def test_dc_removed(self):
        rate = 22050
        t = np.arange(rate) / rate
        dc_plus_tone = (0.5 + 0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        out = high_pass_filter(dc_plus_tone, rate, cutoff_hz=80.0)
        assert abs(float(np.mean(out))) < 0.05, "DC offset should be removed"

    def test_tone_kept(self):
        rate = 22050
        t = np.arange(rate) / rate
        tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        out = high_pass_filter(tone, rate, cutoff_hz=80.0)
        # Zero-phase filter: energy must survive (allow edge transients).
        assert float(np.max(np.abs(out))) > 0.3

    def test_empty_input(self):
        assert high_pass_filter(np.empty(0, dtype=np.float32), 22050).size == 0


# ── preprocess chain ─────────────────────────────────────────────────


class TestPreprocess:
    def test_full_chain_stereo_to_target_rate(self):
        settings = get_settings()
        n = 8000
        stereo = np.column_stack([np.ones(n), -np.ones(n)])  # cancels to silence
        out = preprocess(stereo, 8000, settings.sample_rate, mono=True,
                         do_normalize=False)
        assert out.ndim == 1
        np.testing.assert_allclose(out, 0.0, atol=1e-6)

    def test_normalize_applied(self):
        x = np.full(1000, 0.1, dtype=np.float32)
        out = preprocess(x, 22050, 22050, do_normalize=True)
        assert np.isclose(float(np.max(np.abs(out))), 0.95, atol=1e-5)


# ── AudioData ────────────────────────────────────────────────────────


class TestAudioData:
    def test_duration_and_unpack(self):
        data = AudioData(samples=np.zeros(22050, dtype=np.float32), sample_rate=22050)
        samples, rate = data
        assert rate == 22050
        assert data.duration_seconds == pytest.approx(1.0)
        assert samples.size == 22050

    def test_is_empty(self):
        assert AudioData(samples=np.empty(0, dtype=np.float32), sample_rate=1).is_empty


# ── File & bytes loading ─────────────────────────────────────────────


class TestLoadAudio:
    def test_load_wav_roundtrip(self, wav_factory, sine_440):
        path = wav_factory("tone.wav", sine_440)
        audio = load_audio(path, get_settings().sample_rate)
        assert audio.sample_rate == get_settings().sample_rate
        assert audio.samples.ndim == 1
        assert abs(audio.duration_seconds - 2.0) < 0.05

    def test_load_stereo_wav_mono_downmix(self, wav_factory, sine_440):
        settings = get_settings()
        stereo = np.column_stack([sine_440, sine_440])
        path = wav_factory("stereo.wav", stereo, settings.sample_rate)
        audio = load_audio(path, settings.sample_rate)
        assert audio.samples.ndim == 1
        assert audio.channels == 2

    def test_missing_file_raises_filenotfound(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_audio(tmp_path / "nope.wav")

    def test_unsupported_suffix(self, tmp_path):
        bogus = tmp_path / "notes.txt"
        bogus.write_text("not audio")
        with pytest.raises(AudioLoadError, match="Unsupported"):
            load_audio(bogus)

    def test_corrupt_wav_raises_audioloaderror(self, tmp_path):
        bad = tmp_path / "corrupt.wav"
        bad.write_bytes(b"\x00\x01\x02\x03" * 64)
        with pytest.raises(AudioLoadError):
            load_audio(bad)

    def test_silent_file_loads_but_is_all_zero(self, wav_factory):
        settings = get_settings()
        path = wav_factory("silence.wav", np.zeros(settings.sample_rate, dtype=np.float32))
        audio = load_audio(path, settings.sample_rate)
        np.testing.assert_array_equal(audio.samples, 0.0)

    def test_very_short_file(self, wav_factory):
        settings = get_settings()
        tiny = np.zeros(64, dtype=np.float32)  # ~3 ms
        path = wav_factory("tiny.wav", tiny)
        audio = load_audio(path, settings.sample_rate)
        assert audio.samples.size >= 0  # must not raise

    def test_flac_roundtrip(self, wav_factory, sine_440):
        settings = get_settings()
        path = wav_factory("tone.flac", sine_440)
        audio = load_audio(path, settings.sample_rate)
        assert audio.samples.ndim == 1

    def test_load_bytes_wav(self, sine_440, tmp_path):
        import io

        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, sine_440, get_settings().sample_rate, format="WAV", subtype="PCM_16")
        audio = load_audio_bytes(buf.getvalue(), get_settings().sample_rate,
                                 filename="clip.wav")
        assert audio.samples.ndim == 1

    def test_load_bytes_empty_raises(self):
        with pytest.raises(AudioLoadError, match="Empty"):
            load_audio_bytes(b"")

    def test_load_bytes_garbage_raises(self):
        with pytest.raises(AudioLoadError):
            load_audio_bytes(b"definitely not audio bytes" * 100, filename="junk.wav")
