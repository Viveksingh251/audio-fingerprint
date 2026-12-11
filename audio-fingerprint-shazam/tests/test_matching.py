"""Tests for the matcher, Δt voting, tolerance, scoring, and recognition pipelines."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from afshazam.config import get_settings
from afshazam.database import FingerprintRepository, InMemoryFingerprintStore
from afshazam.fingerprint.hashing import Hash
from afshazam.matching import Matcher, MatchTimings, RecognitionOutput
from afshazam.pipelines.index_pipeline import index_samples
from afshazam.pipelines.recognize_pipeline import recognize_samples


@pytest.fixture()
def matcher(repo: FingerprintRepository) -> Matcher:
    return Matcher(repo)


def _index_sine(repo: FingerprintRepository, sine_440, title: str) -> None:
    index_samples(sine_440, get_settings().sample_rate, title, repo)


def test_match_same_signal(sine_440, matcher: Matcher) -> None:
    settings = get_settings()
    _index_sine(matcher.repo, sine_440, "Known Song")
    result = recognize_samples(sine_440, settings.sample_rate, matcher)
    assert result.is_match
    assert result.best is not None
    assert result.best.title == "Known Song"
    assert result.best.confidence > 0.5
    assert result.timings.total_ms >= 0.0
    assert result.timings.lookup_ms >= 0.0
    assert result.timings.vote_ms >= 0.0


def test_match_snippet_from_middle(sine_440, matcher: Matcher) -> None:
    """The classic use case: a 1 s cut from the middle identifies the song."""
    settings = get_settings()
    _index_sine(matcher.repo, sine_440, "Snippet Source")
    snippet = sine_440[int(0.5 * settings.sample_rate): int(1.5 * settings.sample_rate)]
    result = recognize_samples(snippet, settings.sample_rate, matcher)
    assert result.is_match
    assert result.best is not None
    assert result.best.title == "Snippet Source"


def test_no_match_for_unindexed_signal(sine_440, matcher: Matcher) -> None:
    settings = get_settings()
    result = recognize_samples(sine_440, settings.sample_rate, matcher)
    assert not result.is_match
    assert result.matches == []


def test_confidence_zero_when_nothing_matches(matcher: Matcher) -> None:
    empty = RecognitionOutput(matches=[], query_hashes=100, matched_hashes=0, duration_seconds=2.0)
    assert not empty.is_match
    assert empty.best is None


def test_matcher_ranks_best_first(sine_440, matcher: Matcher) -> None:
    """Two indexed 'songs' — the query should prefer the exact one."""
    settings = get_settings()
    rng = np.random.default_rng(42)
    noise_song = rng.normal(0, 0.2, size=len(sine_440)).astype(np.float32)
    index_samples(sine_440, settings.sample_rate, "Exact", matcher.repo)
    index_samples(noise_song, settings.sample_rate, "Noise", matcher.repo)

    result = recognize_samples(sine_440, settings.sample_rate, matcher)
    assert result.is_match
    assert result.matches[0].title == "Exact"
    confidences = [m.confidence for m in result.matches]
    assert confidences == sorted(confidences, reverse=True)


def test_match_empty_hashes(matcher: Matcher) -> None:
    result = matcher.match([])
    assert result.query_hashes == 0
    assert not result.is_match
    assert isinstance(result.timings, MatchTimings)


def test_match_exact_delta_alignment_and_top_k() -> None:
    store = InMemoryFingerprintStore()
    s1 = store.add_track(title="Winner", artist="Artist A")
    s2 = store.add_track(title="Runner Up", artist="Artist B")
    s3 = store.add_track(title="Weak Match", artist="Artist C")

    # Winner has 5 hashes aligned at Δt = 100; Runner Up has 3 at Δt = 50; Weak has 1.
    store.add_hashes(s1, [Hash(1000 + i, 100 + i * 10) for i in range(5)])
    store.add_hashes(s2, [Hash(1000 + i, 50 + i * 10) for i in range(3)])
    store.add_hashes(s3, [Hash(1000, 10)])

    # Query hashes shifted to anchor = i * 10 (plus tuple input compatibility).
    query = [(1000 + i, i * 10, None) for i in range(5)]
    out = Matcher(store).match(query, query_duration=1.0, top_k=2, min_confidence=0.5)

    assert out.is_match
    assert len(out.matches) == 2
    assert out.matches[0].title == "Winner"
    assert out.matches[0].aligned_hashes == 5
    assert out.matches[0].offset_frames == 100
    assert out.matches[0].confidence == pytest.approx(1.0)
    assert out.matches[1].title == "Runner Up"
    assert out.matches[1].aligned_hashes == 3
    assert out.matches[1].offset_frames == 50


def test_match_tolerance_absorbs_time_jitter() -> None:
    store = InMemoryFingerprintStore()
    tid = store.add_track(title="Jittered Track")
    # DB hashes at offsets 100, 111, 119, 130, 141 -> Δt values: 100, 101, 99, 100, 101.
    db_offsets = [100, 111, 119, 130, 141]
    store.add_hashes(tid, [Hash(5000 + i, off) for i, off in enumerate(db_offsets)])
    query = [Hash(5000 + i, i * 10) for i in range(5)]

    strict = Matcher(store, tolerance=0, min_confidence=0.8).match(query)
    assert strict.best is not None
    assert strict.best.aligned_hashes == 2  # only Δt=100 has 2 exact votes
    assert not strict.is_match              # 2/5 = 0.4 < 0.8

    tolerant = Matcher(store, tolerance=1, min_confidence=0.8).match(query)
    assert tolerant.best is not None
    assert tolerant.best.aligned_hashes == 5  # Δt in {99, 100, 101} all combine!
    assert tolerant.best.confidence == pytest.approx(1.0)
    assert tolerant.is_match


def test_match_min_score_and_incoherent_no_match() -> None:
    store = InMemoryFingerprintStore()
    tid = store.add_track(title="Random Noise")
    # 5 matching hashes, all at completely inconsistent Δt values (0, 20, 40, 60, 80).
    store.add_hashes(tid, [Hash(2000 + i, i * 30) for i in range(5)])
    query = [Hash(2000 + i, i * 10) for i in range(5)]

    out = Matcher(store, tolerance=0, min_confidence=0.35, min_aligned_hashes=2).match(query)
    assert not out.is_match
    assert out.matches == []  # filtered out because max coherent peak is 1 < 2

    # With min_aligned_hashes=1 and require_confident=True, low-confidence candidate is dropped.
    out_req = Matcher(store, tolerance=0, min_confidence=0.35).match(query, require_confident=True)
    assert not out_req.is_match
    assert out_req.matches == []


def test_match_emits_performance_timing_logs(caplog) -> None:
    store = InMemoryFingerprintStore()
    tid = store.add_track(title="Logged")
    store.add_hashes(tid, [Hash(700 + i, 20 + i) for i in range(4)])
    query = [Hash(700 + i, i) for i in range(4)]

    with caplog.at_level(logging.INFO, logger="afshazam.matching.matcher"):
        out = Matcher(store).match(query)

    assert out.timings.total_ms >= out.timings.lookup_ms
    assert out.timings.total_ms >= out.timings.vote_ms
    records = [r for r in caplog.records if r.message == "Match completed"]
    assert len(records) == 1
    assert hasattr(records[0], "lookup_ms")
    assert hasattr(records[0], "vote_ms")
    assert hasattr(records[0], "total_ms")


def test_matcher_validation_errors() -> None:
    store = InMemoryFingerprintStore()
    with pytest.raises(ValueError, match="tolerance"):
        Matcher(store, tolerance=-1)
    with pytest.raises(ValueError, match="min_confidence"):
        Matcher(store, min_confidence=1.5)
    with pytest.raises(ValueError, match="min_aligned_hashes"):
        Matcher(store, min_aligned_hashes=0)

    m = Matcher(store)
    with pytest.raises(ValueError, match="top_k"):
        m.match([], top_k=-1)
    assert m.match([Hash(1, 0)], top_k=0).matches == []
