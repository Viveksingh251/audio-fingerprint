"""Unit tests: fingerprint / hash generation.

Checks packing round-trips, determinism, fan-value behavior, Δt bounds,
index-mode deduplication, and the edge cases guarded by the fingerprinter.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.unit

from afshazam.config import get_settings
from afshazam.fingerprint.fingerprinter import (
    EmptyFingerprintError,
    fingerprint_samples,
)
from afshazam.fingerprint.hashing import (
    Hash,
    generate_fingerprints,
    generate_hashes,
    pack_hash,
    unpack_all,
    unpack_hash,
)
from afshazam.fingerprint.peaks import Peak
from tests.utils import audio_generator as agen


def _peaks_grid(n_frames=20, freqs=(5, 15, 25), start=0):
    """Deterministic peak grid spaced 2 frames apart (valid Δt range)."""
    return [
        Peak(freq_bin=f, frame=start + i * 2, value_db=-10.0)
        for i in range(n_frames)
        for f in freqs
    ]


# ── pack/unpack ──────────────────────────────────────────────────────


class TestPacking:
    def test_round_trip(self):
        for f1, dt, f2 in [(0, 0, 0), (123, 45, 678), (1 << 19, 1 << 15, 1 << 19)]:
            packed = pack_hash(f1, f2, dt)
            assert unpack_hash(packed) == (f1, dt, f2)

    def test_hash_fits_int64(self):
        packed = pack_hash(1 << 19, 1 << 19, 1 << 15)
        assert packed < (1 << 56)

    @pytest.mark.parametrize("f1,f2,dt", [(-1, 0, 0), (0, -1, 0), (0, 0, -1),
                                          (1 << 20, 0, 0), (0, 1 << 20, 0),
                                          (0, 0, 1 << 16)])
    def test_out_of_range_raises(self, f1, f2, dt):
        with pytest.raises(ValueError):
            pack_hash(f1, f2, dt)

    def test_unpack_all_shapes(self):
        hashes = [Hash(value=pack_hash(1, 3, 2), anchor_frame=i) for i in range(4)]
        f1, dt, f2 = unpack_all(hashes)
        assert f1.size == dt.size == f2.size == 4
        np.testing.assert_array_equal(f1, 1)
        np.testing.assert_array_equal(dt, 2)
        np.testing.assert_array_equal(f2, 3)


# ── generate_hashes ──────────────────────────────────────────────────


class TestGenerateHashes:
    def test_empty_and_single_peak(self):
        assert generate_hashes([]) == []
        assert generate_hashes([Peak(1, 0, -10.0)]) == []

    def test_deterministic(self):
        peaks = _peaks_grid()
        h1 = generate_hashes(peaks, fan_value=5)
        h2 = generate_hashes(peaks, fan_value=5)
        assert [(h.value, h.anchor_frame) for h in h1] == \
               [(h.value, h.anchor_frame) for h in h2]

    def test_fan_value_caps_pairs_per_anchor(self):
        peaks = _peaks_grid(n_frames=30, freqs=tuple(range(2, 22)))
        h_fan1 = generate_hashes(peaks, fan_value=1, min_time_delta=1,
                                 max_time_delta=50, target_zone_size=50)
        h_fan5 = generate_hashes(peaks, fan_value=5, min_time_delta=1,
                                 max_time_delta=50, target_zone_size=50)
        assert len(h_fan1) < len(h_fan5), "larger fan must produce more hashes"

    def test_delta_t_within_bounds(self):
        peaks = _peaks_grid()
        min_dt, max_dt = 2, 10
        for h in generate_hashes(peaks, fan_value=100, min_time_delta=min_dt,
                                 max_time_delta=max_dt, target_zone_size=20):
            _f1, dt, _f2 = unpack_hash(h.value)
            assert min_dt <= dt <= max_dt, f"Δt={dt} outside [{min_dt}, {max_dt}]"

    def test_target_zone_limits_horizon(self):
        peaks = _peaks_grid(n_frames=40)
        hashes = generate_hashes(peaks, fan_value=1000, min_time_delta=1,
                                 max_time_delta=100, target_zone_size=6)
        assert all(unpack_hash(h.value)[1] <= 6 for h in hashes)

    def test_anchor_frame_stored(self):
        peaks = [Peak(freq_bin=3, frame=4, value_db=-10.0),
                 Peak(freq_bin=8, frame=6, value_db=-10.0)]
        hashes = generate_hashes(peaks, fan_value=5, min_time_delta=1,
                                 max_time_delta=10, target_zone_size=10)
        assert hashes and all(h.anchor_frame == 4 for h in hashes)

    def test_song_id_attached(self):
        peaks = _peaks_grid()
        hashes = generate_hashes(peaks, song_id=42)
        assert all(h.song_id == 42 for h in hashes)

    def test_invalid_params_raise(self):
        peaks = _peaks_grid()
        with pytest.raises(ValueError, match="fan_value"):
            generate_hashes(peaks, fan_value=0)
        with pytest.raises(ValueError, match="target_zone_size"):
            generate_hashes(peaks, target_zone_size=0)
        with pytest.raises(ValueError, match="max_time_delta"):
            generate_hashes(peaks, min_time_delta=10, max_time_delta=5)

    def test_deduplicate_removes_pairs(self):
        peaks = [Peak(5, 0, -10.0), Peak(5, 2, -10.0), Peak(5, 2, -10.0)]
        plain = generate_hashes(peaks, fan_value=10, min_time_delta=1,
                                max_time_delta=5, target_zone_size=5)
        dedup = generate_hashes(peaks, fan_value=10, min_time_delta=1,
                                max_time_delta=5, target_zone_size=5,
                                deduplicate=True)
        assert len(dedup) <= len(plain)

    def test_accepts_numpy_peak_array(self):
        arr = np.array([[0, 5, -10], [2, 9, -10], [4, 5, -10]], dtype=np.float64)
        hashes = generate_hashes(arr, fan_value=5, min_time_delta=1,
                                 max_time_delta=10, target_zone_size=10)
        # Anchor frame 0 pairs with 2 and 4; anchor 2 pairs with 4.
        assert len(hashes) == 3
        assert {h.anchor_frame for h in hashes} == {0, 2}

    def test_fingerprints_index_mode_requires_song_id(self):
        with pytest.raises(ValueError, match="song_id"):
            generate_fingerprints(_peaks_grid(), mode="index")


# ── fingerprint_samples (end-to-end micro pipeline) ──────────────────


class TestFingerprintSamples:
    def test_tone_produces_hashes(self):
        settings = get_settings()
        result = fingerprint_samples(agen.sine_wave(1000.0, 3.0, settings.sample_rate),
                                     settings.sample_rate)
        assert result.hashes, "3 s tone must produce hashes"
        assert result.peaks
        assert result.duration_seconds > 0

    def test_deterministic_hashes(self):
        settings = get_settings()
        samples = agen.structured_song(4.0, settings.sample_rate)
        r1 = fingerprint_samples(samples, settings.sample_rate)
        r2 = fingerprint_samples(samples, settings.sample_rate)
        assert [h.value for h in r1.hashes] == [h.value for h in r2.hashes]

    def test_too_short_raises(self):
        settings = get_settings()
        tiny = agen.sine_wave(440.0, 0.1, settings.sample_rate)
        with pytest.raises(EmptyFingerprintError, match="too short"):
            fingerprint_samples(tiny, settings.sample_rate)

    def test_silent_raises(self):
        settings = get_settings()
        with pytest.raises(EmptyFingerprintError, match="silent"):
            fingerprint_samples(np.zeros(settings.sample_rate, dtype=np.float32),
                                settings.sample_rate)

    def test_near_silent_raises(self):
        settings = get_settings()
        with pytest.raises(EmptyFingerprintError):
            fingerprint_samples(agen.near_silence(1.0, settings.sample_rate),
                                settings.sample_rate)

    def test_non_1d_raises(self):
        with pytest.raises(ValueError, match="1-D"):
            fingerprint_samples(np.zeros((100, 2), dtype=np.float32), 22050)

    def test_nonfinite_scrubbed(self):
        settings = get_settings()
        samples = agen.sine_wave(440.0, 1.5, settings.sample_rate)
        samples[:10] = np.nan
        result = fingerprint_samples(samples, settings.sample_rate)
        assert result.hashes  # NaNs scrubbed, fingerprinting proceeds

    def test_index_mode_dedups_more_than_query(self):
        settings = get_settings()
        samples = agen.structured_song(4.0, settings.sample_rate)
        query = fingerprint_samples(samples, settings.sample_rate, mode="query")
        index = fingerprint_samples(samples, settings.sample_rate, mode="index",
                                    song_id=1)
        assert len(index.hashes) <= len(query.hashes)

    def test_as_tuples(self):
        settings = get_settings()
        result = fingerprint_samples(agen.sine_wave(440.0, 1.5, settings.sample_rate),
                                     settings.sample_rate)
        tuples = result.as_tuples()
        assert all(len(t) == 3 for t in tuples)
