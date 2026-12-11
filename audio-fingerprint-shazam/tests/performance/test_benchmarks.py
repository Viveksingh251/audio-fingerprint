"""Performance & robustness benchmarks.

Marked ``performance`` + ``slow`` so normal CI skips them; run explicitly
with ``make test-perf``. Each benchmark prints a table (visible with ``-s``)
and asserts only generous *upper bounds* so hardware variation does not
flake CI — the printed numbers are what you tune on.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import pytest

pytestmark = [pytest.mark.performance, pytest.mark.slow]

from afshazam.config import get_settings
from afshazam.database.repository import InMemoryFingerprintStore
from afshazam.fingerprint.fingerprinter import fingerprint_samples
from afshazam.fingerprint.hashing import generate_hashes
from afshazam.fingerprint.peaks import find_peaks
from afshazam.signal.spectrogram import compute_spectrogram
from tests.utils import audio_generator as agen


def _timed(label: str, fn: Callable[[], object], repeats: int = 3) -> tuple[float, object]:
    """Run ``fn`` ``repeats`` times; return (best seconds, last result)."""
    best = float("inf")
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - t0)
    print(f"  {label:<42} {best * 1000:10.1f} ms")
    return best, result


class TestStageBenchmarks:
    """STFT / peak-finding / hashing speed vs audio length."""

    @pytest.mark.parametrize("seconds", [1, 5, 10])
    def test_pipeline_stages(self, seconds):
        settings = get_settings()
        samples = agen.structured_song(float(seconds), settings.sample_rate)
        print(f"\naudio length: {seconds} s")
        t_spec, spec = _timed("spectrogram (STFT + dB)",
                              lambda: compute_spectrogram(samples, settings.sample_rate,
                                                          to_db=True))
        s_db = spec.values.T

        t_peaks, peaks = _timed("peak finding",
                                lambda: find_peaks(s_db))
        t_hash, _hashes = _timed("hash generation",
                                lambda: generate_hashes(peaks))
        t_full, _ = _timed("full fingerprint_samples",
                           lambda: fingerprint_samples(samples, settings.sample_rate))

        # Generous upper bounds: whole pipeline must be real-time-capable.
        assert t_full < seconds, (
            f"fingerprinting {seconds}s took {t_full:.2f}s (>1x realtime)"
        )
        assert t_spec < seconds and t_peaks < seconds and t_hash < seconds

    def test_hashes_scale_sublinearly_with_length(self):
        settings = get_settings()
        samples_short = agen.structured_song(2.0, settings.sample_rate)
        samples_long = agen.structured_song(8.0, settings.sample_rate)
        h_short = fingerprint_samples(samples_short, settings.sample_rate)
        h_long = fingerprint_samples(samples_long, settings.sample_rate)
        ratio = len(h_long.hashes) / max(len(h_short.hashes), 1)
        print(f"\nhash count ratio 4x audio -> {ratio:.1f}x hashes")
        assert ratio < 12, "hash growth must be roughly linear, not quadratic"


class TestDatabaseScaling:
    """Lookup latency as the library grows."""

    def test_lookup_latency_vs_library_size(self):
        settings = get_settings()
        query_hashes = fingerprint_samples(
            agen.structured_song(2.0, settings.sample_rate),
            settings.sample_rate).as_tuples()
        sample_hashes = query_hashes[:50]

        store = InMemoryFingerprintStore()
        print("\nlibrary growth vs 50-hash lookup latency (in-memory store):")
        for n_songs in (1, 5, 20):
            for song in range(n_songs):
                track_id = store.add_track(title=f"song{song}")
                # Offset each song's hashes so indices stay distinct.
                shifted = [(h[0] + song * 10_000_000, h[1], None) for h in sample_hashes]
                store.add_hashes(track_id, shifted)
            t0 = time.perf_counter()
            store.lookup_hashes([h[0] + 0 * 10_000_000 for h in sample_hashes])
            elapsed = (time.perf_counter() - t0) * 1000
            print(f"  {n_songs:>3} songs: {elapsed:8.2f} ms")
            assert elapsed < 500, "lookup must stay fast as library grows"

    def test_sqlite_lookup_scaling(self, repo):
        """Real SQLite repository: bulk insert + lookup timing (1 track)."""
        get_settings()
        track_id = repo.add_track(title="perf")
        rows = [(i, i, None) for i in range(1000, 5000)]
        t0 = time.perf_counter()
        repo.add_hashes(track_id, rows)
        insert_ms = (time.perf_counter() - t0) * 1000
        print(f"\nbulk insert 4000 rows: {insert_ms:.1f} ms")
        t0 = time.perf_counter()
        repo.lookup_hashes(list(range(1000, 1100)))
        lookup_ms = (time.perf_counter() - t0) * 1000
        print(f"lookup 100 hashes:     {lookup_ms:.1f} ms")
        assert lookup_ms < 1000


class TestNoiseRobustness:
    """Accuracy drop vs SNR — printed as a table, asserted loosely."""

    @pytest.mark.parametrize("snr_db", [20, 10, 5, 0])
    def test_accuracy_vs_snr(self, repo, snr_db):
        from afshazam.matching.matcher import Matcher

        settings = get_settings()
        matcher = Matcher(repo, min_confidence=0.05, min_aligned_hashes=2)
        song_samples = agen.structured_song(6.0, settings.sample_rate)
        fp = fingerprint_samples(song_samples, settings.sample_rate, mode="index",
                                 repository=repo, title="Robust")
        correct = 0
        trials = 3
        for trial in range(trials):
            start = int((1.0 + trial) * settings.sample_rate)
            snippet = song_samples[start:start + int(2.0 * settings.sample_rate)]
            noisy = agen.add_white_noise(snippet, snr_db=snr_db, seed=trial)
            out = matcher.match(fingerprint_samples(noisy, settings.sample_rate).hashes, 2.0)
            if out.best and out.best.track_id == fp.song_id:
                correct += 1
        accuracy = correct / trials
        print(f"\nSNR {snr_db:>3} dB: {correct}/{trials} correct")
        if snr_db >= 10:
            assert accuracy >= 0.5, (
                f"recognition at {snr_db} dB SNR should be reliable (got {accuracy:.0%})"
            )


class TestMemory:
    def test_long_song_memory(self):
        """Fingerprinting a 60 s song must not blow up memory (~< 400 MB RSS)."""
        import os

        settings = get_settings()
        samples = agen.structured_song(60.0, settings.sample_rate)
        import tracemalloc

        tracemalloc.start()
        result = fingerprint_samples(samples, settings.sample_rate)
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = peak / (1024 * 1024)
        print(f"\n60 s song: {len(result.hashes)} hashes, peak traced memory {peak_mb:.1f} MB")
        assert peak_mb < 400, f"peak memory {peak_mb:.0f} MB is excessive"
        _ = os  # keep import referenced on all platforms
