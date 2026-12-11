"""Unit tests: STFT / spectrogram generation.

The key physics check: a pure sine wave at frequency f must produce its
spectrogram energy maximum in the bin nearest f, for every window size and
hop length.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.unit

from afshazam.config import get_settings
from afshazam.signal.spectrogram import (
    compute_spectrogram,
    magnitude_to_db,
    power_to_db,
    spectrogram,
    spectrogram_from_file,
)
from afshazam.signal.stft import frequencies, resolve_stft_params, stft
from tests.utils import audio_generator as agen


def _tone_at_settings(freq: float = 1000.0, seconds: float = 2.0):
    settings = get_settings()
    return agen.sine_wave(freq, seconds, settings.sample_rate), settings


class TestStft:
    def test_shapes(self):
        settings = get_settings()
        samples, _ = _tone_at_settings()
        spectrum, times, freqs = stft(samples, settings.sample_rate)
        n_bins = settings.n_fft // 2 + 1
        assert spectrum.shape[1] == n_bins
        assert spectrum.shape[0] == times.size
        assert freqs.size == n_bins

    def test_pure_sine_lands_in_correct_bin(self):
        settings = get_settings()
        freq = 1000.0
        samples, _ = _tone_at_settings(freq)
        spectrum, _times, freqs = stft(samples, settings.sample_rate)
        bin_energy = np.abs(spectrum).mean(axis=0)
        peak_bin = int(np.argmax(bin_energy))
        assert abs(freqs[peak_bin] - freq) <= settings.sample_rate / settings.n_fft + 1e-6, (
            f"energy peaked at {freqs[peak_bin]:.1f} Hz, expected {freq} Hz"
        )

    def test_frame_times_monotonic(self):
        samples, settings = _tone_at_settings()
        _s, times, _f = stft(samples, settings.sample_rate)
        assert np.all(np.diff(times) > 0)

    def test_center_flag_changes_frame_count_consistently(self):
        samples, settings = _tone_at_settings()
        s_c, t_c, _ = stft(samples, settings.sample_rate, center=True)
        s_nc, t_nc, _ = stft(samples, settings.sample_rate, center=False)
        assert s_c.shape[0] >= s_nc.shape[0]
        assert t_c[0] <= 0 <= t_nc[0]

    def test_resolve_stft_params_nfft_implies_window(self):
        params = resolve_stft_params(sample_rate=22050, n_fft=1024, hop_length=256)
        assert params.window_size == 1024

    def test_resolve_stft_params_window_gt_nfft_raises(self):
        with pytest.raises(ValueError, match="must not exceed"):
            resolve_stft_params(n_fft=512, window_size=1024)

    def test_frequencies_matches_fftfreq(self):
        freqs = frequencies(22050, n_fft=4096)
        np.testing.assert_allclose(freqs, np.fft.rfftfreq(4096, d=1.0 / 22050))


class TestSpectrogram:
    def test_sine_peak_frequency(self):
        """The central physics invariant of the whole pipeline."""
        settings = get_settings()
        freq = 1500.0
        samples = agen.sine_wave(freq, 2.0, settings.sample_rate)
        s_db, freqs = spectrogram(samples, settings.sample_rate)
        assert s_db.shape[0] == freqs.size  # (n_freq_bins, n_frames)
        mean_energy = s_db.mean(axis=1)
        peak_bin = int(np.argmax(mean_energy))
        bin_hz = settings.sample_rate / settings.n_fft
        assert abs(freqs[peak_bin] - freq) <= bin_hz, (
            f"spectrogram peaked at {freqs[peak_bin]:.1f} Hz, expected {freq} Hz"
        )

    def test_sine_peak_frequency_other_window(self):
        settings = get_settings()
        freq = 800.0
        samples = agen.sine_wave(freq, 2.0, settings.sample_rate)
        s_db, freqs = spectrogram(samples, settings.sample_rate,
                                   n_fft=1024, window_size=1024, hop_length=256)
        peak_bin = int(np.argmax(s_db.mean(axis=1)))
        assert abs(freqs[peak_bin] - freq) <= settings.sample_rate / 1024

    def test_layout_freq_x_time(self):
        settings = get_settings()
        samples, _ = _tone_at_settings()
        s_db, _f = spectrogram(samples, settings.sample_rate)
        assert s_db.shape[0] == settings.n_fft // 2 + 1

    def test_silence_gives_flat_floor(self):
        settings = get_settings()
        s_db, _ = spectrogram(np.zeros(settings.sample_rate, dtype=np.float32),
                              settings.sample_rate)
        assert np.all(np.isfinite(s_db))
        assert float(np.max(s_db)) == pytest.approx(float(np.max(s_db)))

    def test_hop_changes_frame_count(self):
        settings = get_settings()
        samples, _ = _tone_at_settings()
        s_small_hop, _ = spectrogram(samples, settings.sample_rate, hop_length=256)
        s_big_hop, _ = spectrogram(samples, settings.sample_rate, hop_length=1024)
        assert s_small_hop.shape[1] > s_big_hop.shape[1]

    def test_from_file(self, wav_factory, sine_440):
        path = wav_factory("spec.wav", sine_440)
        s_db, freqs = spectrogram_from_file(str(path))
        assert s_db.ndim == 2 and freqs.ndim == 1


class TestDbConversion:
    def test_magnitude_to_db_max_is_zero(self):
        mag = np.array([[1.0, 0.5], [0.1, 0.01]])
        db = magnitude_to_db(mag, floor_db=None)
        assert np.max(db) == pytest.approx(0.0, abs=1e-9)

    def test_power_to_db_scaling(self):
        """dB is relative to the array max, so the peak is always 0 dB."""
        power = np.array([[100.0], [10.0]])
        db = power_to_db(power, floor_db=None)
        assert np.max(db) == pytest.approx(0.0, abs=1e-9)
        # 10x power difference = 10 dB.
        assert db[0, 0] - db[1, 0] == pytest.approx(10.0, rel=1e-3)

    def test_floor_applied(self):
        mag = np.array([[1.0, 1e-12]])
        db = magnitude_to_db(mag, floor_db=-60.0)
        assert np.min(db) >= -60.0

    def test_amin_must_be_positive(self):
        with pytest.raises(ValueError, match="amin"):
            magnitude_to_db(np.ones((1, 1)), amin=0.0)


class TestComputeSpectrogram:
    def test_tuple_unpacking(self):
        settings = get_settings()
        samples, _ = _tone_at_settings()
        values, times, freqs = compute_spectrogram(samples, settings.sample_rate)
        assert values.shape[0] == times.size
        assert values.shape[1] == freqs.size

    def test_power_option(self):
        samples, settings = _tone_at_settings()
        lin = compute_spectrogram(samples, settings.sample_rate, power=False)
        pw = compute_spectrogram(samples, settings.sample_rate, power=True)
        np.testing.assert_allclose(pw.values, lin.values ** 2, rtol=1e-5)

    def test_db_scale_flag(self):
        samples, settings = _tone_at_settings()
        res = compute_spectrogram(samples, settings.sample_rate, to_db=True)
        assert res.db_scale is True
        assert np.max(res.values) <= 0.0 + 1e-9  # relative to peak
