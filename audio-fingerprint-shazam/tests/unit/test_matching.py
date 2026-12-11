"""Unit tests: matching & scoring logic.

Uses an :class:`InMemoryFingerprintStore` (fast, no DB) populated with
hand-crafted hash indices so every scenario is exact:
perfect match, partial match, no match, and Δt histogram correctness.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit

from afshazam.config import get_settings
from afshazam.database.repository import InMemoryFingerprintStore
from afshazam.fingerprint.fingerprinter import fingerprint_samples
from afshazam.fingerprint.hashing import Hash
from afshazam.matching.matcher import Matcher, _score_time_deltas
from tests.utils import audio_generator as agen


def _hash(value: int, anchor: int) -> Hash:
    return Hash(value=value, anchor_frame=anchor)


class InMemoryEndToEnd:
    """Helper: index a synthetic song into an in-memory store, return pieces."""

    @staticmethod
    def index_song(store: InMemoryFingerprintStore, title: str, freq: float,
                   duration: float = 6.0) -> int:
        settings = get_settings()
        samples = agen.sine_wave(freq, duration, settings.sample_rate)
        result = fingerprint_samples(samples, settings.sample_rate, mode="query")
        track_id = store.add_track(title=title, duration_seconds=duration)
        store.add_hashes(track_id, result.as_tuples())
        return track_id


@pytest.fixture()
def store():
    return InMemoryFingerprintStore()


@pytest.fixture()
def matcher(store):
    m = Matcher(store, min_confidence=0.05, min_aligned_hashes=2)
    m.cache = m.cache  # HashCache created internally; no redis under tests
    return m


class TestMatcherScenarios:
    def test_perfect_match(self, matcher, store):
        settings = get_settings()
        track_id = InMemoryEndToEnd.index_song(store, "Song A", 880.0)
        snippet = agen.sine_wave(880.0, 2.0, settings.sample_rate)  # start of song
        result = fingerprint_samples(snippet, settings.sample_rate)
        out = matcher.match(result.hashes, 2.0)
        assert out.matches, "identical snippet must match"
        assert out.best.track_id == track_id
        assert out.best.confidence >= 0.5
        assert out.is_match
        assert out.matched_hashes > 0

    def test_offset_match_reports_alignment(self, matcher, store):
        settings = get_settings()
        # Non-periodic structured song: no spurious symmetry offsets.
        song = agen.structured_song(8.0, settings.sample_rate)
        result_fp = fingerprint_samples(song, settings.sample_rate, mode="query")
        track_id = store.add_track(title="Song B", duration_seconds=8.0)
        store.add_hashes(track_id, result_fp.as_tuples())
        snippet = song[int(3.0 * settings.sample_rate):int(5.0 * settings.sample_rate)]
        result = fingerprint_samples(snippet, settings.sample_rate)
        out = matcher.match(result.hashes, 2.0)
        assert out.best.track_id == track_id
        expected_frames = int(3.0 * settings.sample_rate / settings.hop_length)
        # Generous window: peak times at the snippet boundary shift with the
        # analysis window/hop, so allow ~1 s of discretization slop.
        tolerance_frames = settings.sample_rate // settings.hop_length
        assert abs(out.best.offset_frames - expected_frames) <= tolerance_frames, (
            f"offset {out.best.offset_frames} vs expected ~{expected_frames}"
        )

    def test_no_match_unknown_audio(self, matcher, store):
        InMemoryEndToEnd.index_song(store, "Song C", 440.0)
        settings = get_settings()
        noise = agen.white_noise(2.0, settings.sample_rate, seed=999)
        result = fingerprint_samples(noise, settings.sample_rate)
        out = matcher.match(result.hashes, 2.0)
        # Either no matches at all, or matches below the confidence threshold.
        assert not out.is_match, f"noise should not confidently match: {out.best}"

    def test_empty_hashes(self, matcher):
        out = matcher.match([])
        assert out.matches == []
        assert out.query_hashes == 0

    def test_top_k_limit(self, matcher, store):
        settings = get_settings()
        for i, freq in enumerate((440.0, 550.0, 660.0)):
            InMemoryEndToEnd.index_song(store, f"T{i}", freq)
        snippet = agen.sine_wave(440.0, 2.0, settings.sample_rate)
        result = fingerprint_samples(snippet, settings.sample_rate)
        out = matcher.match(result.hashes, 2.0, top_k=2)
        assert len(out.matches) <= 2

    def test_matches_ranked_descending(self, matcher, store):
        settings = get_settings()
        InMemoryEndToEnd.index_song(store, "Hit", 880.0)
        InMemoryEndToEnd.index_song(store, "Other", 300.0)
        snippet = agen.sine_wave(880.0, 2.0, settings.sample_rate)
        result = fingerprint_samples(snippet, settings.sample_rate)
        out = matcher.match(result.hashes, 2.0, top_k=3)
        confs = [m.confidence for m in out.matches]
        assert confs == sorted(confs, reverse=True)

    def test_invalid_arguments(self, matcher):
        with pytest.raises(ValueError):
            matcher.match([_hash(1, 0)], tolerance=-1)
        with pytest.raises(ValueError):
            matcher.match([_hash(1, 0)], min_confidence=2.0)
        with pytest.raises(ValueError):
            matcher.match([_hash(1, 0)], min_aligned_hashes=0)

    def test_is_match_without_matches(self, matcher):
        out = matcher.match([])
        assert not out.is_match
        assert out.best is None


class TestScoreTimeDeltas:
    def test_perfect_alignment_single_bin(self):
        # All hits on track 7 share Δt = 100.
        import numpy as np

        tids = np.array([7] * 5, dtype=np.int64)
        dts = np.array([100] * 5, dtype=np.int64)
        win_tids, scores, win_dts = _score_time_deltas(tids, dts, tolerance=0)
        assert win_tids[0] == 7
        assert scores[0] == 5
        assert win_dts[0] == 100

    def test_tolerance_windows_merge_nearby_bins(self):
        import numpy as np

        # Δt spread across 99, 100, 101 → tolerance 1 merges to 5 votes.
        tids = np.array([1] * 5, dtype=np.int64)
        dts = np.array([99, 100, 100, 101, 100], dtype=np.int64)
        _t, scores_tol0, _ = _score_time_deltas(tids, dts, tolerance=0)
        _t, scores_tol1, _ = _score_time_deltas(tids, dts, tolerance=1)
        assert scores_tol1[0] == 5
        assert scores_tol0[0] == 3

    def test_two_tracks_separated(self):
        import numpy as np

        tids = np.array([1, 1, 1, 2, 2, 2, 2], dtype=np.int64)
        dts = np.array([10, 10, 10, 50, 50, 50, 51], dtype=np.int64)
        # tolerance=1 merges track 2's 50/51 bins into 4 votes > track 1's 3.
        win_tids, scores, _ = _score_time_deltas(tids, dts, tolerance=1)
        assert win_tids[0] == 2
        assert scores[0] == 4

    def test_empty(self):
        import numpy as np

        empty = np.empty(0, dtype=np.int64)
        tids, scores, dts = _score_time_deltas(empty, empty, 0)
        assert tids.size == scores.size == dts.size == 0


class TestOffsetSeconds:
    def test_offset_seconds_conversion(self, matcher, store):
        settings = get_settings()
        InMemoryEndToEnd.index_song(store, "Song D", 500.0, 8.0)
        song = agen.sine_wave(500.0, 8.0, settings.sample_rate)
        snippet = song[int(2.0 * settings.sample_rate):int(4.0 * settings.sample_rate)]
        result = fingerprint_samples(snippet, settings.sample_rate)
        out = matcher.match(result.hashes, 2.0)
        hop_seconds = settings.hop_length / settings.sample_rate
        assert out.best.offset_seconds == pytest.approx(
            out.best.offset_frames * hop_seconds, abs=1e-6)
