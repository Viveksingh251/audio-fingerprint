"""Unit tests: peak extraction / constellation map.

Mostly works on *synthetic spectrograms with known peaks* so the test does
not depend on the STFT itself being correct.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.unit

from afshazam.config import get_settings
from afshazam.fingerprint.peaks import (
    Peak,
    constellation_map,
    find_peaks,
    peaks_to_array,
    peaks_to_matrix,
)
from afshazam.signal.spectrogram import spectrogram
from tests.utils import audio_generator as agen


def _synthetic_spec(n_freq=100, n_frames=200, peaks=((10, 20, -10.0), (50, 100, -12.0)),
                    background_db=-60.0):
    """Spectrogram of pure background with injected single-cell peaks.

    Each peak is widened to a small Gaussian-ish blob so it is a genuine
    strict local maximum (not a flagged plateau).
    """
    arr = np.full((n_freq, n_frames), background_db, dtype=np.float64)
    coords = []
    for fb, fr, amp in peaks:
        arr[fb, fr] = amp
        coords.append((fb, fr))
        # Neighbors slightly lower -> strict local max.
        for df, dt in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if 0 <= fb + df < n_freq and 0 <= fr + dt < n_frames:
                arr[fb + df, fr + dt] = amp - 3.0
    return arr, coords


class TestFindPeaksSynthetic:
    def test_detects_injected_peaks(self):
        arr, coords = _synthetic_spec()
        peaks = find_peaks(arr, threshold_db=-30.0, neighborhood_size=2)
        found = {(p.freq_bin, p.frame) for p in peaks}
        for c in coords:
            assert c in found, f"injected peak {c} not detected; found {found}"

    def test_quiet_background_not_detected(self):
        arr, _ = _synthetic_spec(background_db=-60.0)
        peaks = find_peaks(arr, threshold_db=-30.0, neighborhood_size=2)
        assert all(p.value_db >= -30.0 for p in peaks)

    def test_threshold_too_high_returns_empty(self):
        arr, _ = _synthetic_spec()
        assert find_peaks(arr, threshold_db=+10.0, neighborhood_size=2) == []

    def test_flat_plateau_rejected(self):
        arr = np.full((20, 20), -10.0)  # constant: no strict maxima
        assert find_peaks(arr, threshold_db=-30.0, neighborhood_size=2) == []

    def test_empty_input(self):
        assert find_peaks(np.empty((0, 0)), threshold_db=-30.0) == []

    def test_1d_input_raises(self):
        with pytest.raises(ValueError, match="2-D"):
            find_peaks(np.zeros(10))

    def test_sorted_by_frame_then_freq(self):
        arr, _ = _synthetic_spec(peaks=((50, 20, -10.0), (10, 80, -10.0), (30, 20, -11.0)))
        peaks = find_peaks(arr, threshold_db=-30.0, neighborhood_size=2)
        keys = [(p.frame, p.freq_bin) for p in peaks]
        assert keys == sorted(keys)

    def test_invalid_threshold_mode(self):
        arr, _ = _synthetic_spec()
        with pytest.raises(ValueError, match="threshold_mode"):
            find_peaks(arr, threshold_mode="bogus")

    def test_top_n_per_frame_caps_density(self):
        rng = np.random.default_rng(0)
        arr = rng.uniform(-40, -5, size=(60, 60))
        capped = find_peaks(arr, threshold_db=-45.0, neighborhood_size=1,
                            top_n_per_frame=2)
        from collections import Counter

        per_frame = Counter(p.frame for p in capped)
        assert max(per_frame.values()) <= 2

    def test_time_first_layout(self):
        arr, _coords = _synthetic_spec(peaks=((10, 20, -10.0),))
        peaks_tf = find_peaks(arr.T, threshold_db=-30.0, neighborhood_size=2,
                              time_first=True)
        assert {(p.freq_bin, p.frame) for p in peaks_tf} >= {(10, 20)}

    def test_neighborhood_tuple_radii(self):
        arr, coords = _synthetic_spec()
        peaks = find_peaks(arr, threshold_db=-30.0, neighborhood_size=(1, 3))
        assert {(p.freq_bin, p.frame) for p in peaks} >= set(coords)

    def test_invalid_radii_raise(self):
        arr, _ = _synthetic_spec()
        with pytest.raises(ValueError):
            find_peaks(arr, neighborhood_size=(0, 0))


class TestFindPeaksOnRealSpectrogram:
    def test_tone_produces_peaks_at_correct_bin(self):
        settings = get_settings()
        freq = 2000.0
        s_db, freqs = spectrogram(agen.sine_wave(freq, 3.0, settings.sample_rate),
                                  settings.sample_rate)
        peaks = find_peaks(s_db)
        assert peaks, "a loud pure tone must produce peaks"
        bin_hz = settings.sample_rate / settings.n_fft
        peak_bins = {p.freq_bin for p in peaks}
        assert any(abs(freqs[b] - freq) <= bin_hz * 2 for b in peak_bins), (
            f"no peak near {freq} Hz; bins={sorted(peak_bins)[:10]}"
        )

    def test_determinism(self):
        settings = get_settings()
        s_db, _ = spectrogram(agen.sine_wave(440.0, 1.5, settings.sample_rate),
                              settings.sample_rate)
        p1 = find_peaks(s_db)
        p2 = find_peaks(s_db)
        assert [(p.frame, p.freq_bin, p.value_db) for p in p1] == \
               [(p.frame, p.freq_bin, p.value_db) for p in p2]

    def test_silence_produces_no_peaks(self):
        settings = get_settings()
        s_db, _ = spectrogram(np.zeros(settings.sample_rate, dtype=np.float32),
                              settings.sample_rate)
        assert find_peaks(s_db) == []


class TestConstellationMap:
    def test_accepts_numpy_time_first(self):
        arr, coords = _synthetic_spec()
        peaks = constellation_map(arr, threshold=-30.0, neighborhood_size=2,
                                  time_first=False)
        assert {(p.freq_bin, p.frame) for p in peaks} >= set(coords)

    def test_as_array_shape(self):
        arr, _ = _synthetic_spec()
        out = constellation_map(arr, threshold=-30.0, neighborhood_size=2,
                                time_first=False, as_array=True)
        assert out.ndim == 2 and out.shape[1] == 3

    def test_peaks_to_array_roundtrip(self):
        peaks = [Peak(freq_bin=3, frame=7, value_db=-12.0)]
        arr = peaks_to_array(peaks)
        np.testing.assert_allclose(arr, [[7.0, 3.0, -12.0]])

    def test_peaks_to_matrix_layouts(self):
        peaks = [Peak(freq_bin=2, frame=5, value_db=-12.0)]
        ft = peaks_to_matrix(peaks, n_freq_bins=10, n_frames=20, time_first=False)
        assert ft.shape == (10, 20) and ft[2, 5]
        tf = peaks_to_matrix(peaks, n_freq_bins=10, n_frames=20, time_first=True)
        assert tf.shape == (20, 10) and tf[5, 2]
