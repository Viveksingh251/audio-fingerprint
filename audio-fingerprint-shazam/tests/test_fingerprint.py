"""Unit tests for peak finding and hashing."""

from __future__ import annotations

import numpy as np
import pytest

from afshazam.audio.synth import sine_mix, sine_wave
from afshazam.config import get_settings
from afshazam.fingerprint import (
    DT_BITS,
    F1_BITS,
    F2_BITS,
    Peak,
    constellation_map,
    find_peaks,
    fingerprint_samples,
    generate_fingerprints,
    generate_hashes,
    pack_hash,
    peaks_to_array,
    peaks_to_matrix,
    unpack_all,
    unpack_hash,
)
from afshazam.signal import compute_spectrogram, spectrogram


# ── peaks / constellation map ────────────────────────────────────
def test_find_peaks_on_synthetic_spikes() -> None:
    """A sparse spectrogram with isolated spikes yields exactly those peaks."""
    s_db = np.full((50, 50), -40.0)
    s_db[10, 20] = 0.0
    s_db[30, 40] = 5.0
    peaks = find_peaks(s_db)
    assert {(p.freq_bin, p.frame) for p in peaks} == {(10, 20), (30, 40)}
    assert peaks[0].as_tuple() == (20, 10, 0.0)
    assert peaks[1].time_index == 40
    assert peaks[1].frequency_bin == 30
    assert peaks[1].amplitude == 5.0


def test_find_peaks_respects_threshold() -> None:
    s_db = np.full((20, 20), -40.0)
    s_db[5, 5] = -30.0  # below -20 floor -> ignored
    peaks = find_peaks(s_db, threshold_db=-20.0)
    assert all(p.value_db >= -20.0 for p in peaks)
    assert peaks == []


def test_find_peaks_ignores_flat_constant_region_and_empty() -> None:
    flat = np.full((30, 30), 0.0)  # above threshold everywhere, but no local contrast
    assert find_peaks(flat, threshold_db=-20.0) == []
    assert find_peaks(np.empty((0, 10))) == []


def test_find_peaks_configurable_rectangular_neighborhood() -> None:
    s_db = np.full((40, 40), -50.0)
    s_db[10, 10] = 0.0
    s_db[10, 14] = -5.0   # 4 frames away in time
    s_db[16, 10] = -3.0   # 6 bins away in frequency

    # Radius (3, 3): all 3 spikes are outside each other's 7x7 box.
    small = find_peaks(s_db, threshold_db=-20.0, neighborhood_size=(3, 3))
    assert len(small) == 3

    # Radius (4, 5): time=14 is within 5 of time=10 (suppressed), freq=16 is outside 4.
    rect = find_peaks(s_db, threshold_db=-20.0, neighborhood_size=(4, 5))
    assert {(p.freq_bin, p.frame) for p in rect} == {(10, 10), (16, 10)}


def test_find_peaks_local_mean_and_median_thresholds() -> None:
    """Adaptive local thresholding adapts to varying background levels."""
    s_db = np.full((40, 40), -60.0)
    # Quiet region spike at -35 dB (25 dB above -60 local background).
    s_db[8, 8] = -35.0
    # Loud region background at -15 dB with a small bump at -13 dB (only +2 dB).
    s_db[20:35, 20:35] = -15.0
    s_db[27, 27] = -13.0
    # Strong peak in the loud region at -2 dB (+13 dB above -15 background).
    s_db[30, 30] = -2.0

    peaks_mean = find_peaks(
        s_db,
        neighborhood_size=2,
        threshold_mode="local_mean",
        relative_threshold=8.0,
        local_neighborhood_size=4,
    )
    coords = {(p.freq_bin, p.frame) for p in peaks_mean}
    assert (8, 8) in coords
    assert (30, 30) in coords
    assert (27, 27) not in coords  # only +2 dB above local mean

    # Adding an absolute floor (-20 dB) suppresses the quiet -35 dB peak.
    peaks_gated = find_peaks(
        s_db,
        threshold_db=-20.0,
        neighborhood_size=2,
        threshold_mode="local_mean",
        relative_threshold=8.0,
        local_neighborhood_size=4,
    )
    gated_coords = {(p.freq_bin, p.frame) for p in peaks_gated}
    assert (30, 30) in gated_coords
    assert (8, 8) not in gated_coords
    assert (27, 27) not in gated_coords

    # Local median resists nearby strong spikes even in a small neighborhood.
    peaks_med = find_peaks(
        s_db,
        neighborhood_size=2,
        threshold_mode="local_median",
        relative_threshold=8.0,
        local_neighborhood_size=3,
    )
    med_coords = {(p.freq_bin, p.frame) for p in peaks_med}
    assert {(8, 8), (30, 30)} <= med_coords
    assert (27, 27) not in med_coords


def test_find_peaks_top_n_per_frame_and_per_band() -> None:
    s_db = np.full((30, 10), -50.0)
    # Four well-separated peaks in frame 3 across frequency bins.
    s_db[2, 3] = -10.0   # band 0 [0..10)
    s_db[8, 3] = -2.0    # band 0 [0..10) — strongest in band 0
    s_db[15, 3] = -5.0   # band 1 [10..20)
    s_db[25, 3] = -1.0   # band 2 [20..30) — strongest overall

    top2_frame = find_peaks(s_db, threshold_db=-20.0, min_distance=2, top_n_per_frame=2)
    assert [(p.freq_bin, p.frame) for p in top2_frame] == [(8, 3), (25, 3)]

    top1_band = find_peaks(
        s_db,
        threshold_db=-20.0,
        min_distance=2,
        top_n_per_band=1,
        freq_bands=[(0, 10), (10, 20), (20, 30)],
    )
    assert [(p.freq_bin, p.frame) for p in top1_band] == [(8, 3), (15, 3), (25, 3)]

    # Equal integer band partitioning (3 bands of 10 bins each).
    top1_int_bands = find_peaks(
        s_db, threshold_db=-20.0, min_distance=2, top_n_per_band=1, freq_bands=3,
    )
    assert [(p.freq_bin, p.frame) for p in top1_int_bands] == [(8, 3), (15, 3), (25, 3)]


def test_constellation_map_with_spectrogram_result_and_array_output() -> None:
    sample_rate = 16000
    n_fft = 1024
    tone = sine_mix([500.0, 1500.0], duration=0.5, sample_rate=sample_rate)
    spec_res = compute_spectrogram(
        tone, sample_rate, n_fft=n_fft, hop_length=256, window="hamming", to_db=True,
    )

    peaks_list = constellation_map(
        spec_res,
        neighborhood_size=(3, 5),
        threshold=-20.0,
        top_n_per_frame=2,
    )
    peaks_arr = constellation_map(
        spec_res,
        neighborhood_size=(3, 5),
        threshold=-20.0,
        top_n_per_frame=2,
        as_array=True,
    )
    assert peaks_arr.shape == (len(peaks_list), 3)
    assert np.allclose(peaks_arr, peaks_to_array(peaks_list))

    # Every peak falls near 500 Hz or 1500 Hz bins.
    expected_bins = {round(500.0 * n_fft / sample_rate), round(1500.0 * n_fft / sample_rate)}
    found_bins = {p.frequency_bin for p in peaks_list}
    assert all(any(abs(fb - eb) <= 1 for eb in expected_bins) for fb in found_bins)

    # Raw time-first array matches SpectrogramResult.
    peaks_raw = constellation_map(
        spec_res.values, neighborhood_size=(3, 5), threshold=-20.0, top_n_per_frame=2,
    )
    assert peaks_raw == peaks_list


def test_find_peaks_robust_to_additive_noise() -> None:
    sample_rate = 16000
    n_fft = 1024
    noisy_tone = sine_wave(
        freq=1000.0, duration=0.6, sample_rate=sample_rate, noise_level=0.2, seed=42,
    )
    spec_res = compute_spectrogram(
        noisy_tone, sample_rate, n_fft=n_fft, hop_length=256, window="hamming", to_db=True,
    )
    peaks = constellation_map(
        spec_res,
        neighborhood_size=(3, 6),
        threshold_mode="local_median",
        relative_threshold=12.0,
        top_n_per_frame=2,
    )
    expected_bin = round(1000.0 * n_fft / sample_rate)
    assert len(peaks) > 0
    assert all(abs(p.frequency_bin - expected_bin) <= 1 for p in peaks)


def test_find_peaks_validation_errors() -> None:
    arr = np.zeros((10, 10))
    with pytest.raises(ValueError, match="2-D"):
        find_peaks(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="threshold_mode"):
        find_peaks(arr, threshold_mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="neighborhood_size"):
        find_peaks(arr, neighborhood_size=0)
    with pytest.raises(ValueError, match="top_n_per_frame"):
        find_peaks(arr, top_n_per_frame=0)
    with pytest.raises(ValueError, match="top_n_per_band"):
        find_peaks(arr, top_n_per_band=0)


def test_find_peaks_sine_produces_peaks(sine_440) -> None:
    s_db, _ = spectrogram(sine_440)
    peaks = find_peaks(s_db)
    assert len(peaks) > 10
    # All peaks lie within spectrogram bounds.
    assert max(p.frame for p in peaks) < s_db.shape[1]
    assert max(p.freq_bin for p in peaks) < s_db.shape[0]


def test_peaks_to_matrix_roundtrip() -> None:
    peaks = [Peak(freq_bin=3, frame=7, value_db=1.0)]
    matrix = peaks_to_matrix(peaks, n_freq_bins=10, n_frames=10)
    assert matrix[3, 7] and matrix.sum() == 1
    matrix_tf = peaks_to_matrix(peaks, n_freq_bins=10, n_frames=10, time_first=True)
    assert matrix_tf[7, 3] and matrix_tf.sum() == 1
    assert peaks_to_array([]).shape == (0, 3)


# ── hashing ──────────────────────────────────────────────────────
def test_pack_unpack_roundtrip() -> None:
    for f1, f2, dt in [(0, 0, 0), (123, 45, 7), ((1 << F1_BITS) - 1, (1 << F2_BITS) - 1, (1 << DT_BITS) - 1)]:
        packed = pack_hash(f1, f2, dt)
        assert packed < (1 << 64)
        assert unpack_hash(packed) == (f1, dt, f2)


def test_pack_rejects_out_of_range() -> None:
    with pytest.raises(ValueError, match="f1"):
        pack_hash(1 << F1_BITS, 0, 0)
    with pytest.raises(ValueError, match="delta_t"):
        pack_hash(0, 0, 1 << DT_BITS)


def test_generate_hashes_fan_out(sine_440) -> None:
    s_db, _ = spectrogram(sine_440)
    peaks = find_peaks(s_db)
    settings = get_settings()
    hashes = generate_hashes(peaks)
    assert len(hashes) > 0
    # Each anchor generates at most fan_value hashes.
    from collections import Counter

    per_anchor = Counter(h.anchor_frame for h in hashes)
    assert max(per_anchor.values()) <= settings.fan_value
    assert min(h.anchor_frame for h in hashes) >= min(p.frame for p in peaks)


def test_unpack_all_shape() -> None:
    hashes = generate_hashes([Peak(f, f, 0.0) for f in range(10)])
    f1, dt, f2 = unpack_all(hashes)
    assert len(f1) == len(dt) == len(f2) == len(hashes)


def test_pack_supports_high_fft_bins_within_signed_int64() -> None:
    """Bins >= 1024 (e.g. n_fft=4096) pack cleanly and fit in signed BIGINT."""
    packed = pack_hash(2048, 1999, 500)
    assert packed < (1 << 63)
    assert unpack_hash(packed) == (2048, 500, 1999)


def test_generate_hashes_configurable_fan_and_time_delta() -> None:
    peaks = [
        Peak(freq_bin=10, frame=0, value_db=0.0),
        Peak(freq_bin=20, frame=1, value_db=0.0),
        Peak(freq_bin=30, frame=5, value_db=0.0),
        Peak(freq_bin=40, frame=10, value_db=0.0),
        Peak(freq_bin=50, frame=30, value_db=0.0),  # beyond max_time_delta=15
    ]
    hashes = generate_hashes(
        peaks,
        fan_value=2,
        min_time_delta=2,
        max_time_delta=15,
        target_zone_size=15,
        song_id=99,
    )
    # Anchor frame=0 skips frame=1 (dt=1 < 2), pairs with frame=5 (dt=5) and frame=10 (dt=10);
    # stops at fan_value=2 (also frame=30 exceeds max_time_delta=15).
    anchor0 = [h for h in hashes if h.anchor_frame == 0]
    assert len(anchor0) == 2
    assert [unpack_hash(h.value) for h in anchor0] == [(10, 5, 30), (10, 10, 40)]
    assert all(h.song_id == 99 and h.time_offset == h.anchor_frame for h in hashes)


def test_generate_hashes_deterministic_for_unsorted_and_array_inputs() -> None:
    peaks = [
        Peak(freq_bin=100, frame=10, value_db=-5.0),
        Peak(freq_bin=50, frame=2, value_db=-1.0),
        Peak(freq_bin=80, frame=5, value_db=-3.0),
        Peak(freq_bin=120, frame=15, value_db=-2.0),
    ]
    ordered = generate_hashes(peaks, fan_value=2, max_time_delta=20, song_id=7)
    reversed_peaks = generate_hashes(list(reversed(peaks)), fan_value=2, max_time_delta=20, song_id=7)
    from_array = generate_hashes(peaks_to_array(peaks), fan_value=2, max_time_delta=20, song_id=7)
    assert ordered == reversed_peaks == from_array


def test_generate_fingerprints_tuples_and_modes() -> None:
    peaks = [Peak(10, 0, 0.0), Peak(20, 4, 0.0), Peak(10, 0, 0.0)]  # duplicate peak
    query_tuples = generate_fingerprints(peaks, mode="query", fan_value=2, max_time_delta=10)
    assert len(query_tuples) == 2  # query mode preserves raw occurrences by default
    assert all(len(t) == 3 and t[2] is None for t in query_tuples)

    index_tuples = generate_fingerprints(peaks, song_id=42, mode="index", fan_value=2, max_time_delta=10)
    assert index_tuples == [(pack_hash(10, 20, 4), 0, 42)]

    with pytest.raises(ValueError, match="song_id"):
        generate_fingerprints(peaks, mode="index")


def test_hashing_validation_errors() -> None:
    peaks = [Peak(10, 0, 0.0), Peak(20, 2, 0.0)]
    with pytest.raises(ValueError, match="fan_value"):
        generate_hashes(peaks, fan_value=0)
    with pytest.raises(ValueError, match="max_time_delta"):
        generate_hashes(peaks, min_time_delta=10, max_time_delta=5)
    with pytest.raises(ValueError, match="mode"):
        generate_fingerprints(peaks, mode="invalid")  # type: ignore[arg-type]


# ── end-to-end fingerprinter ─────────────────────────────────────
def test_fingerprint_samples(sine_440) -> None:
    result = fingerprint_samples(sine_440)
    assert result.hashes and result.peaks
    assert result.mode == "query"
    assert result.song_id is None
    assert all(h.song_id is None for h in result.hashes)
    assert result.as_tuples() == [h.as_tuple() for h in result.hashes]
    assert result.duration_seconds == pytest.approx(2.0, rel=0.1)


def test_fingerprint_index_and_query_modes(repo, song_and_snippet) -> None:
    from afshazam.matching.matcher import Matcher

    song, snippet = song_and_snippet
    settings = get_settings()

    indexed = fingerprint_samples(
        song,
        settings.sample_rate,
        mode="index",
        repository=repo,
        title="Sine Song",
    )
    assert indexed.mode == "index"
    assert indexed.song_id is not None
    assert repo.count_hashes_for_track(indexed.song_id) == len(indexed.hashes)
    assert all(t[2] == indexed.song_id for t in indexed.as_tuples())

    query = fingerprint_samples(snippet, settings.sample_rate, mode="query")
    assert query.mode == "query"
    assert query.song_id is None
    match_out = Matcher(repo).match(query.hashes, query.duration_seconds)
    assert match_out.is_match
    assert match_out.best is not None and match_out.best.title == "Sine Song"


def test_fingerprint_samples_index_mode_requires_id_or_repo(sine_440) -> None:
    with pytest.raises(ValueError, match="song_id or repository"):
        fingerprint_samples(sine_440, mode="index")


def test_fingerprint_deterministic(sine_440) -> None:
    h1 = [h.value for h in fingerprint_samples(sine_440).hashes]
    h2 = [h.value for h in fingerprint_samples(sine_440).hashes]
    assert h1 == h2


def test_fingerprint_time_invariance(sine_440) -> None:
    """Hash *sets* of a signal and its shifted copy overlap (robustness core)."""
    settings = get_settings()
    shift = int(0.25 * settings.sample_rate)
    original = {h.value for h in fingerprint_samples(sine_440[: shift * 6]).hashes}
    shifted = {h.value for h in fingerprint_samples(sine_440[shift: shift * 8]).hashes}
    overlap = original & shifted
    assert len(overlap) > 0, "time-shifted copies should share hashes"
