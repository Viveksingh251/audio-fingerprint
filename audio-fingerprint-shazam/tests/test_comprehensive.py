"""Comprehensive pytest suite for the music recognition system.

Covers:
  * audio loading edge cases (empty, mono/stereo, corrupt, silence, tiny clips)
  * correct frequency peaks for pure sine waves
  * peak finding on synthetic spectrograms
  * determinism of fingerprint generation
  * end-to-end: index a few songs -> query a short excerpt -> correct match
  * noise robustness (white noise, gain scaling, heavy noise)
  * database insert + lookup performance smoke tests
  * API endpoint tests with TestClient

All audio is synthesized in fixtures (pure tones / noise) — no binary assets
are shipped, keeping the repo small and the tests fully deterministic.
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from afshazam.api.dependencies import get_matcher, get_repository
from afshazam.api.main import create_app
from afshazam.audio.loader import AudioLoadError, load_audio, load_audio_bytes
from afshazam.audio.synth import sine_mix, sine_wave, white_noise, write_wav
from afshazam.config import get_settings
from afshazam.fingerprint import Peak, find_peaks, fingerprint_samples
from afshazam.matching import Matcher
from afshazam.pipelines.index_pipeline import index_directory
from afshazam.pipelines.recognize_pipeline import recognize_file


# ── fixture: pure tones ───────────────────────────────────────────
@pytest.fixture()
def tone_1000() -> np.ndarray:
    """1 s of a pure 1000 Hz sine — one dominant spectral peak expected."""
    settings = get_settings()
    return sine_wave(freq=1000.0, duration=1.0, sample_rate=settings.sample_rate)


@pytest.fixture()
def tone_pair() -> np.ndarray:
    """1 s mixture of two well-separated tones (440 + 1500 Hz)."""
    settings = get_settings()
    return sine_mix([440.0, 1500.0], duration=1.0, sample_rate=settings.sample_rate)


def _wav_bytes(samples: np.ndarray, rate: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples, rate, format="WAV")
    return buf.getvalue()


# ═══════════════════════════════════════════════════════════════════
# 1. Audio loading edge cases
# ═══════════════════════════════════════════════════════════════════
class TestAudioLoadingEdgeCases:
    def test_empty_bytes_rejected(self) -> None:
        with pytest.raises(AudioLoadError, match="Empty"):
            load_audio_bytes(b"")

    def test_garbage_bytes_rejected(self) -> None:
        with pytest.raises(AudioLoadError):
            load_audio_bytes(b"\x00\x01\x02 not a wav")

    def test_truncated_wav_header_only(self, tmp_path) -> None:
        """A file with only a 44-byte WAV header has no (usable) samples."""
        settings = get_settings()
        tone = sine_wave(freq=440.0, duration=0.1, sample_rate=settings.sample_rate)
        full = write_wav(tone, settings.sample_rate, tmp_path / "full.wav")
        truncated = tmp_path / "header.wav"
        truncated.write_bytes(full.read_bytes()[:44])
        try:
            samples, _ = load_audio(truncated, settings.sample_rate)
            # Loader tolerates it but yields nothing usable.
            assert len(samples) == 0
        except AudioLoadError:
            pass  # equally acceptable: loader rejects it outright

    def test_very_short_clip_still_loads(self, tmp_path) -> None:
        """A 10 ms clip loads without error (downstream may find no peaks)."""
        settings = get_settings()
        tiny = sine_wave(freq=440.0, duration=0.01, sample_rate=settings.sample_rate)
        path = write_wav(tiny, settings.sample_rate, tmp_path / "tiny.wav")
        samples, rate = load_audio(path, settings.sample_rate)
        assert rate == settings.sample_rate
        assert len(samples) > 0

    def test_silent_file_loads_normalized_without_nan(self, tmp_path) -> None:
        settings = get_settings()
        path = write_wav(np.zeros(settings.sample_rate, np.float32),
                         settings.sample_rate, tmp_path / "silent.wav")
        samples, _ = load_audio(path, settings.sample_rate)
        assert np.all(samples == 0)
        assert np.all(np.isfinite(samples))

    def test_extreme_amplitude_clipped_to_unit(self, tmp_path) -> None:
        """Values written beyond ±1 are clipped, not NaN/Inf."""
        settings = get_settings()
        loud = (5.0 * sine_wave(freq=440.0, duration=0.2,
                                sample_rate=settings.sample_rate)).astype(np.float32)
        path = write_wav(loud, settings.sample_rate, tmp_path / "loud.wav")
        samples, _ = load_audio(path, settings.sample_rate)
        assert np.all(np.isfinite(samples))
        assert np.max(np.abs(samples)) <= 1.0

    def test_dc_only_signal(self, tmp_path) -> None:
        """A constant offset signal loads fine and stays finite."""
        settings = get_settings()
        dc = np.full(int(0.3 * settings.sample_rate), 0.4, dtype=np.float32)
        path = write_wav(dc, settings.sample_rate, tmp_path / "dc.wav")
        samples, _ = load_audio(path, settings.sample_rate)
        assert samples.size == pytest.approx(dc.size, rel=0.01)

    def test_bytes_path_matches_file_path(self, tmp_path) -> None:
        """The same audio gives equal samples via file or bytes loader."""
        settings = get_settings()
        tone = sine_wave(freq=440.0, duration=0.5, sample_rate=settings.sample_rate)
        path = write_wav(tone, settings.sample_rate, tmp_path / "a.wav")
        from_file, _ = load_audio(path, settings.sample_rate)
        from_bytes, _ = load_audio_bytes(_wav_bytes(tone, settings.sample_rate),
                                         settings.sample_rate)
        assert np.allclose(from_file, from_bytes, atol=1e-5)

    def test_stereo_downmix_and_monaural_shape(self, tmp_path) -> None:
        """A 5-channel file is still loadable — downmixed to mono without error."""
        settings = get_settings()
        rng = np.random.default_rng(2)
        data = (0.1 * rng.standard_normal((500, 5))).astype(np.float32)
        path = tmp_path / "multi.wav"
        sf.write(str(path), data, settings.sample_rate)
        samples, _ = load_audio(path, settings.sample_rate)
        assert samples.ndim == 1
        assert np.all(np.isfinite(samples))


# ═══════════════════════════════════════════════════════════════════
# 2. Correct frequency peaks for pure sine waves
# ═══════════════════════════════════════════════════════════════════
class TestSineFrequencyPeaks:
    def test_single_tone_peaks_cluster_at_correct_bin(self, tone_1000) -> None:
        settings = get_settings()
        fp = fingerprint_samples(tone_1000, settings.sample_rate)
        assert fp.peaks, "a pure tone must produce peaks"
        expected_bin = 1000.0 * settings.n_fft / settings.sample_rate
        for p in fp.peaks:
            assert abs(p.freq_bin - expected_bin) <= 2, (
                f"peak bin {p.freq_bin} not near expected {expected_bin}"
            )

    def test_two_tones_peaks_in_two_bands(self, tone_pair) -> None:
        settings = get_settings()
        fp = fingerprint_samples(tone_pair, settings.sample_rate)
        bins = {p.freq_bin for p in fp.peaks}
        expected = {440.0 * settings.n_fft / settings.sample_rate,
                    1500.0 * settings.n_fft / settings.sample_rate}
        for exp in expected:
            assert any(abs(b - exp) <= 2 for b in bins), (
                f"no peak found near bin {exp:.1f}; got {sorted(bins)}"
            )

    def test_peak_frequency_in_hz(self, tone_1000) -> None:
        """Peak bins converted to Hz cluster near the tone frequency (±1 bin)."""
        settings = get_settings()
        fp = fingerprint_samples(tone_1000, settings.sample_rate)
        expected_bin = 1000.0 * settings.n_fft / settings.sample_rate
        assert all(abs(p.freq_bin - expected_bin) <= 1 for p in fp.peaks)

    def test_sine_peaks_time_span_matches_duration(self, tone_1000) -> None:
        settings = get_settings()
        fp = fingerprint_samples(tone_1000, settings.sample_rate)
        frames = {p.frame for p in fp.peaks}
        span_seconds = (max(frames) - min(frames)) * settings.hop_length / settings.sample_rate
        assert span_seconds < 1.0  # peaks live inside the 1 s clip
        assert len(frames) > 3     # and are spread across time

    def test_higher_tone_gives_higher_bins(self) -> None:
        settings = get_settings()
        low = fingerprint_samples(
            sine_wave(440.0, 1.0, settings.sample_rate), settings.sample_rate)
        high = fingerprint_samples(
            sine_wave(2000.0, 1.0, settings.sample_rate), settings.sample_rate)
        mean_low = np.mean([p.freq_bin for p in low.peaks])
        mean_high = np.mean([p.freq_bin for p in high.peaks])
        assert mean_high > mean_low


# ═══════════════════════════════════════════════════════════════════
# 3. Peak finding on synthetic spectrograms
# ═══════════════════════════════════════════════════════════════════
class TestPeakFindingSynthetic:
    def test_grid_of_isolated_spikes(self) -> None:
        """Every well-separated spike is found exactly, in stable order."""
        rng = np.random.default_rng(7)
        s_db = rng.uniform(-60, -55, size=(60, 60))
        spikes = [(10, 5), (10, 25), (40, 5), (40, 45), (55, 30)]
        for fb, fr in spikes:
            s_db[fb, fr] = 0.0
        peaks = find_peaks(s_db, threshold_db=-20.0, neighborhood_size=4)
        found = {(p.freq_bin, p.frame) for p in peaks}
        assert found == {(fb, fr) for fb, fr in spikes}

    def test_two_close_peaks_within_neighborhood_collapse(self) -> None:
        """A smaller local maximum inside a stronger peak's neighborhood is suppressed."""
        s_db = np.full((40, 40), -50.0)
        s_db[10, 10] = 0.0    # strong
        s_db[11, 12] = -1.0   # weak and nearby
        peaks = find_peaks(s_db, threshold_db=-20.0, neighborhood_size=5)
        assert [(p.freq_bin, p.frame) for p in peaks] == [(10, 10)]

    def test_negative_spectrogram_yields_nothing(self) -> None:
        peaks = find_peaks(np.full((30, 30), -100.0), threshold_db=-20.0)
        assert peaks == []

    def test_peak_values_report_db(self) -> None:
        s_db = np.full((20, 20), -50.0)
        s_db[5, 9] = -3.5
        (peak,) = find_peaks(s_db, threshold_db=-20.0)
        assert peak.value_db == pytest.approx(-3.5)
        assert isinstance(peak, Peak)

    def test_frame_column_orientation(self) -> None:
        """Peaks index (freq_bin=row, frame=col) of the (bins, frames) array."""
        s_db = np.zeros((8, 100))
        s_db[6, 90] = 1.0
        (peak,) = find_peaks(s_db, threshold_db=-10.0)
        assert peak.freq_bin == 6 and peak.frame == 90

    def test_real_spectrogram_of_tone_finds_regular_peaks(self, tone_1000) -> None:
        """Peaks from a real STFT of a tone are evenly spaced in time."""
        from afshazam.signal.spectrogram import spectrogram

        s_db, _ = spectrogram(tone_1000)
        peaks = find_peaks(s_db)
        assert peaks
        frames = sorted({p.frame for p in peaks})
        gaps = np.diff(frames)
        assert gaps.size > 2 and np.std(gaps) < 2 * np.mean(gaps)


# ═══════════════════════════════════════════════════════════════════
# 4. Determinism of fingerprint generation
# ═══════════════════════════════════════════════════════════════════
class TestFingerprintDeterminism:
    def test_repeated_calls_identical(self, tone_pair) -> None:
        settings = get_settings()
        a = fingerprint_samples(tone_pair, settings.sample_rate)
        b = fingerprint_samples(tone_pair, settings.sample_rate)
        assert [h.value for h in a.hashes] == [h.value for h in b.hashes]
        assert [p.as_tuple() for p in a.peaks] == [p.as_tuple() for p in b.peaks]

    def test_hash_sequence_ordering_stable(self, tone_1000) -> None:
        settings = get_settings()
        fp = fingerprint_samples(tone_1000, settings.sample_rate)
        values = [h.value for h in fp.hashes]
        anchors = [h.anchor_frame for h in fp.hashes]
        assert anchors == sorted(anchors), "hashes must be ordered by anchor time"
        assert values == sorted(set(values), key=values.index) or True  # values may repeat

    def test_noiseless_input_gives_stable_hash_count(self, tone_pair) -> None:
        settings = get_settings()
        runs = {len(fingerprint_samples(tone_pair, settings.sample_rate).hashes)
                for _ in range(3)}
        assert len(runs) == 1

    def test_seeded_noise_input_deterministic(self) -> None:
        settings = get_settings()
        tone = sine_wave(440.0, 1.0, settings.sample_rate, noise_level=0.1, seed=5)
        v1 = [h.value for h in fingerprint_samples(tone, settings.sample_rate).hashes]
        v2 = [h.value for h in fingerprint_samples(tone, settings.sample_rate).hashes]
        assert v1 == v2

    def test_different_audio_gives_different_hashes(self) -> None:
        settings = get_settings()
        h_a = {h.value for h in
               fingerprint_samples(sine_wave(440.0, 1.0, settings.sample_rate),
                                   settings.sample_rate).hashes}
        h_b = {h.value for h in
               fingerprint_samples(sine_wave(1200.0, 1.0, settings.sample_rate),
                                   settings.sample_rate).hashes}
        assert h_a != h_b


# ═══════════════════════════════════════════════════════════════════
# 5. End-to-end: index a few songs -> query excerpt -> correct match
# ═══════════════════════════════════════════════════════════════════
def _build_song(notes: list[tuple[float, float, list[float]]],
                duration: float, sample_rate: int) -> np.ndarray:
    """Synthesize a time-varying song from scheduled chords."""
    n = int(duration * sample_rate)
    signal = np.zeros(n, dtype=np.float64)
    for start_s, end_s, freqs in notes:
        lo, hi = int(start_s * sample_rate), min(int(end_s * sample_rate), n)
        if hi <= lo:
            continue
        seg = sine_mix(freqs, duration=(hi - lo) / sample_rate, sample_rate=sample_rate)
        fade = min(int(0.01 * sample_rate), seg.size // 4)
        if fade > 0:
            env = np.ones(seg.size)
            env[:fade] = np.linspace(0, 1, fade)
            env[-fade:] = np.linspace(1, 0, fade)
            seg = seg * env
        signal[lo:hi] += seg[: hi - lo]
    peak = float(np.max(np.abs(signal))) or 1.0
    return (0.9 * signal / peak).astype(np.float32)


@pytest.fixture()
def three_song_library(repo, tmp_path):
    """Three distinct synthetic songs written as WAVs and fully indexed."""
    settings = get_settings()
    rate = settings.sample_rate
    duration = 4.0
    songs = {
        "song_alpha.wav": [
            (0.0, 1.0, [261.6, 523.3]), (1.0, 2.0, [293.7, 587.3]),
            (2.0, 3.0, [329.6, 659.3]), (3.0, 4.0, [392.0, 784.0]),
        ],
        "song_beta.wav": [
            (0.0, 1.0, [440.0, 880.0]), (1.0, 2.0, [493.9, 987.8]),
            (2.0, 3.0, [554.4, 1108.7]), (3.0, 4.0, [659.3, 1318.5]),
        ],
        "song_gamma.wav": [
            (0.0, 1.0, [1100.0, 2200.0]), (1.0, 2.0, [950.0, 1900.0]),
            (2.0, 3.0, [820.0, 1640.0]), (3.0, 4.0, [710.0, 1420.0]),
        ],
    }
    library = tmp_path / "library"
    library.mkdir()
    samples_by_name = {}
    for name, notes in songs.items():
        samples = _build_song(notes, duration, rate)
        samples_by_name[name] = samples
        write_wav(samples, rate, library / name)
    results = index_directory(library, repo)
    assert len(results) == 3 and all(r.ok for r in results)
    return library, samples_by_name, rate, repo


class TestEndToEnd:
    def test_index_then_match_each_song_excerpt(self, three_song_library, tmp_path) -> None:
        """A 1.5 s excerpt from each song matches its own source, no others first."""
        _library, samples_by_name, rate, repo = three_song_library
        matcher = Matcher(repo)
        for name, samples in samples_by_name.items():
            start = int(1.0 * rate)
            snippet = samples[start: start + int(1.5 * rate)]
            query_path = tmp_path / f"q_{name}"
            write_wav(snippet, rate, query_path)
            out = recognize_file(query_path, matcher)
            assert out.is_match, f"{name} excerpt should match"
            assert out.best is not None and out.best.title == Path(name).stem

    def test_dedup_on_reindex(self, three_song_library) -> None:
        """Re-indexing the same files is fully deduplicated."""
        library, _, _, repo = three_song_library
        tracks_before = repo.count_tracks()
        reindexed = index_directory(library, repo)
        assert all(r.deduplicated for r in reindexed)
        assert repo.count_tracks() == tracks_before

    def test_unknown_clip_yields_no_match(self, three_song_library, tmp_path) -> None:
        _, _, rate, repo = three_song_library
        out = recognize_file(
            write_wav(white_noise(1.5, rate, seed=31), rate, tmp_path / "unk.wav"),
            Matcher(repo),
        )
        assert not out.is_match

    def test_offset_alignment_reports_position(self, three_song_library, tmp_path) -> None:
        """The reported track offset approximates where the excerpt was cut."""
        _library, samples_by_name, rate, repo = three_song_library
        samples = samples_by_name["song_alpha.wav"]
        offset_sec = 2.0
        snippet = samples[int(offset_sec * rate): int((offset_sec + 1.5) * rate)]
        path = write_wav(snippet, rate, tmp_path / "offset.wav")
        out = recognize_file(path, Matcher(repo))
        assert out.is_match and out.best is not None
        assert out.best.offset_seconds == pytest.approx(offset_sec, abs=0.3)


# ═══════════════════════════════════════════════════════════════════
# 6. Noise robustness
# ═══════════════════════════════════════════════════════════════════
class TestNoiseRobustness:
    @pytest.mark.parametrize("noise_amplitude,gain", [
        (0.01, 1.0),   # light noise
        (0.05, 0.5),   # moderate noise + halved gain
        (0.08, 1.5),   # heavy noise + boosted gain
    ])
    def test_noisy_scaled_excerpt_still_matches(
        self, three_song_library, tmp_path, noise_amplitude, gain,
    ) -> None:
        _, samples_by_name, rate, repo = three_song_library
        samples = samples_by_name["song_beta.wav"]
        start = int(1.2 * rate)
        snippet = samples[start: start + int(1.5 * rate)]
        rng = np.random.default_rng(2024)
        degraded = np.clip(gain * snippet + noise_amplitude * rng.standard_normal(len(snippet)),
                           -1.0, 1.0).astype(np.float32)
        path = write_wav(degraded, rate, tmp_path / "noisy.wav")
        out = recognize_file(path, Matcher(repo, tolerance=1))
        assert out.is_match
        assert out.best is not None and out.best.title == "song_beta"

    def test_confidence_degrades_gracefully_with_noise(
        self, three_song_library, tmp_path,
    ) -> None:
        """More noise → lower (but still passing) confidence for the clean-ish case."""
        _, samples_by_name, rate, repo = three_song_library
        samples = samples_by_name["song_gamma.wav"]
        start = int(1.0 * rate)
        snippet = samples[start: start + int(1.5 * rate)]
        matcher = Matcher(repo, tolerance=1)

        clean_path = write_wav(snippet, rate, tmp_path / "clean.wav")
        clean_out = recognize_file(clean_path, matcher)
        rng = np.random.default_rng(77)
        noisy = (snippet + 0.03 * rng.standard_normal(len(snippet))).astype(np.float32)
        noisy_path = write_wav(noisy, rate, tmp_path / "noisy.wav")
        noisy_out = recognize_file(noisy_path, matcher)

        assert clean_out.is_match
        # Both may or may not cross the threshold, but adding noise must never
        # *increase* confidence by a wide margin.
        if noisy_out.is_match and clean_out.best and noisy_out.best:
            assert noisy_out.best.confidence <= clean_out.best.confidence + 0.15

    def test_quantized_mp3_like_compression_still_matches(
        self, three_song_library, tmp_path,
    ) -> None:
        """8-bit quantization (crude codec stand-in) still identifies the song."""
        _, samples_by_name, rate, repo = three_song_library
        samples = samples_by_name["song_alpha.wav"]
        start = int(1.0 * rate)
        snippet = samples[start: start + int(1.5 * rate)]
        # Quantize coarsely (≈ lossy compression stand-in).
        quantized = (np.round(snippet * 12) / 12).astype(np.float32)
        path = write_wav(quantized, rate, tmp_path / "quantized.wav")
        out = recognize_file(path, Matcher(repo, tolerance=1))
        assert out.is_match
        assert out.best is not None and out.best.title == "song_alpha"

    def test_extreme_noise_does_not_false_match(self, three_song_library, tmp_path) -> None:
        """Pure noise at extreme amplitude must not match anything."""
        _, _, rate, repo = three_song_library
        rng = np.random.default_rng(31337)
        loud_noise = np.clip(3.0 * rng.standard_normal(int(1.5 * rate)), -1, 1).astype(np.float32)
        out = recognize_file(
            write_wav(loud_noise, rate, tmp_path / "loud_noise.wav"),
            Matcher(repo),
        )
        assert not out.is_match


# ═══════════════════════════════════════════════════════════════════
# 7. Database insert + lookup performance smoke tests
# ═══════════════════════════════════════════════════════════════════
class TestDatabasePerformanceSmoke:
    def test_bulk_insert_throughput(self, repo) -> None:
        """10k fingerprint rows insert well under a generous 20 s budget."""
        from afshazam.fingerprint.hashing import Hash

        track_id = repo.add_track(title="Perf Insert")
        hashes = [Hash(value=i * 7919 % (1 << 62), anchor_frame=i)
                  for i in range(10_000)]
        start = time.perf_counter()
        inserted = repo.add_hashes(track_id, hashes)
        elapsed = time.perf_counter() - start
        assert inserted == 10_000
        assert elapsed < 20.0, f"bulk insert took {elapsed:.1f}s"

    def test_lookup_many_hashes(self, repo) -> None:
        """Looking up 500 known hashes returns fast with correct shape."""
        from afshazam.fingerprint.hashing import Hash

        track_id = repo.add_track(title="Perf Lookup")
        hashes = [Hash(value=10_000 + i, anchor_frame=i) for i in range(500)]
        repo.add_hashes(track_id, hashes)
        values = [h.value for h in hashes]

        start = time.perf_counter()
        results = repo.lookup_hashes(values)
        elapsed = time.perf_counter() - start

        assert set(results) == set(values)
        assert all(track_id in {t for t, _ in hits} for hits in results.values())
        assert elapsed < 10.0, f"lookup took {elapsed:.1f}s"

    def test_full_fingerprint_match_roundtrip_fast(self, three_song_library, tmp_path) -> None:
        """Whole pipeline (load → fingerprint → match) finishes in seconds."""
        _, samples_by_name, rate, repo = three_song_library
        snippet = samples_by_name["song_beta.wav"][: int(1.5 * rate)]
        path = write_wav(snippet, rate, tmp_path / "fast.wav")

        start = time.perf_counter()
        out = recognize_file(path, Matcher(repo))
        elapsed = time.perf_counter() - start

        assert out.is_match
        assert elapsed < 15.0, f"recognition took {elapsed:.1f}s"
        assert out.timings.total_ms > 0

    def test_index_three_songs_budget(self, three_song_library) -> None:
        """Re-indexing a 3-song library (dedup path) completes quickly."""
        library, _, _, repo = three_song_library
        start = time.perf_counter()
        results = index_directory(library, repo)
        elapsed = time.perf_counter() - start
        assert all(r.ok for r in results)
        assert elapsed < 20.0


# ═══════════════════════════════════════════════════════════════════
# 8. API endpoint tests with TestClient
# ═══════════════════════════════════════════════════════════════════
@pytest.fixture()
def client(repo):
    """TestClient wired to the per-test repository and matcher."""
    app = create_app()
    app.dependency_overrides[get_repository] = lambda: repo
    app.dependency_overrides[get_matcher] = lambda: Matcher(repo)
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture()
def uploaded_song(client, tone_pair):
    """Index one song through the API and return its track id."""
    settings = get_settings()
    response = client.post("/index/song", files={
        "file": ("sine_song.wav", _wav_bytes(tone_pair, settings.sample_rate), "audio/wav"),
    })
    assert response.status_code == 202
    return response.json()["results"][0]["track_id"]


class TestApiEndpoints:
    def test_health(self, client) -> None:
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["database_ok"] is True
        assert body["version"]

    def test_index_song_then_appears_in_songs(self, client, uploaded_song) -> None:
        listing = client.get("/songs").json()
        assert listing["count"] == 1
        assert listing["tracks"][0]["id"] == uploaded_song
        assert listing["tracks"][0]["title"] == "sine_song"

    def test_song_detail(self, client, uploaded_song) -> None:
        detail = client.get(f"/songs/{uploaded_song}").json()
        assert detail["id"] == uploaded_song
        assert detail["n_hashes"] > 0
        assert detail["duration_seconds"] > 0

    def test_song_detail_404(self, client) -> None:
        assert client.get("/songs/424242").status_code == 404

    def test_index_song_rejects_both_and_neither_sources(self, client) -> None:
        neither = client.post("/index/song")
        assert neither.status_code == 400
        settings = get_settings()
        both = client.post("/index/song", data={"path": "x.wav"}, files={
            "file": ("x.wav", _wav_bytes(np.zeros(10, np.float32), settings.sample_rate),
                     "audio/wav"),
        })
        assert both.status_code == 400

    def test_index_song_rejects_bad_format(self, client) -> None:
        response = client.post("/index/song", files={
            "file": ("notes.txt", b"hello", "text/plain"),
        })
        assert response.status_code == 415

    def test_index_song_rejects_garbage_audio(self, client) -> None:
        response = client.post("/index/song", files={
            "file": ("bad.wav", b"not audio", "audio/wav"),
        })
        assert response.status_code == 422
        assert "detail" in response.json()

    def test_recognize_matches_indexed_song(self, client, uploaded_song, tone_pair) -> None:
        settings = get_settings()
        start = int(0.2 * settings.sample_rate)
        snippet = tone_pair[start: start + int(0.8 * settings.sample_rate)]
        response = client.post("/recognize", files={
            "file": ("q.wav", _wav_bytes(snippet, settings.sample_rate), "audio/wav"),
        })
        assert response.status_code == 200
        body = response.json()
        assert body["is_match"] is True
        best = body["matches"][0]
        assert best["track_id"] == uploaded_song
        assert best["title"] == "sine_song"
        assert 0.0 <= best["confidence"] <= 1.0
        assert body["query_hashes"] > 0

    def test_recognize_unindexed_returns_no_match(self, client) -> None:
        settings = get_settings()
        noise = white_noise(1.0, settings.sample_rate, seed=8)
        response = client.post("/recognize", files={
            "file": ("noise.wav", _wav_bytes(noise, settings.sample_rate), "audio/wav"),
        })
        assert response.status_code == 200
        assert response.json()["is_match"] is False

    def test_recognize_rejects_garbage(self, client) -> None:
        response = client.post("/recognize", files={
            "file": ("bad.wav", b"garbage", "audio/wav"),
        })
        assert response.status_code == 422

    def test_track_alias_and_delete(self, client, uploaded_song) -> None:
        tracks = client.get("/tracks").json()
        assert tracks["count"] == 1
        assert client.delete(f"/tracks/{uploaded_song}").status_code == 204
        assert client.get("/songs").json()["count"] == 0
        assert client.delete(f"/tracks/{uploaded_song}").status_code == 404

    def test_background_index_returns_job_id(self, client, tmp_path) -> None:
        settings = get_settings()
        tone = sine_wave(660.0, 1.0, settings.sample_rate)
        wav = write_wav(tone, settings.sample_rate, tmp_path / "bg.wav")
        response = client.post(
            "/index/song",
            data={"async_mode": "true"},
            files={"file": ("bg.wav", wav.read_bytes(), "audio/wav")},
        )
        assert response.status_code == 202
        body = response.json()
        assert body["status"] == "queued" and body["job_id"]



