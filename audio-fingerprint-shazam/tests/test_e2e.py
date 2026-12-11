"""Small end-to-end verification test for the full Shazam pipeline.

Exercises: synthetic multi-track library -> WAV encoding -> directory indexing
into SQLite -> noisy, gain-scaled mid-track snippet query -> Δt alignment and
song identification + unknown-audio negative check.
"""

from __future__ import annotations

import numpy as np
import pytest

from afshazam.audio.synth import sine_mix, white_noise, write_wav
from afshazam.config import get_settings
from afshazam.database import FingerprintRepository
from afshazam.matching import Matcher
from afshazam.pipelines.index_pipeline import index_directory
from afshazam.pipelines.recognize_pipeline import recognize_file


def _build_song(notes: list[tuple[float, float, list[float]]],
                duration: float, sample_rate: int) -> np.ndarray:
    """Synthesize a time-varying 'song' from scheduled chords/tones."""
    n_samples = int(duration * sample_rate)
    signal = np.zeros(n_samples, dtype=np.float64)
    for start_s, end_s, freqs in notes:
        lo = int(start_s * sample_rate)
        hi = min(int(end_s * sample_rate), n_samples)
        if hi <= lo:
            continue
        seg = sine_mix(freqs, duration=(hi - lo) / sample_rate, sample_rate=sample_rate)
        # Apply short fade-in/out to avoid click artifacts at note boundaries.
        fade = min(int(0.01 * sample_rate), seg.size // 4)
        if fade > 0:
            env = np.ones(seg.size, dtype=np.float64)
            env[:fade] = np.linspace(0.0, 1.0, fade)
            env[-fade:] = np.linspace(1.0, 0.0, fade)
            seg = seg * env
        signal[lo:hi] += seg[: hi - lo]
    peak = float(np.max(np.abs(signal))) or 1.0
    return (0.9 * signal / peak).astype(np.float32)


def test_end_to_end_index_and_recognize_noisy_snippet(
    repo: FingerprintRepository,
    tmp_path,
) -> None:
    settings = get_settings()
    rate = settings.sample_rate
    duration = 4.0

    # 1. Build a small 3-song library with distinct musical phrases.
    library_dir = tmp_path / "library"
    song_alpha = _build_song(
        [
            (0.0, 0.8, [261.6, 523.3]),
            (0.8, 1.6, [293.7, 587.3]),
            (1.6, 2.4, [329.6, 659.3]),
            (2.4, 3.2, [349.2, 698.5]),
            (3.2, 4.0, [392.0, 784.0]),
        ],
        duration,
        rate,
    )
    song_beta = _build_song(
        [
            (0.0, 0.6, [440.0, 880.0, 1320.0]),
            (0.6, 1.2, [493.9, 987.8, 1481.7]),
            (1.2, 1.8, [554.4, 1108.7, 1663.0]),
            (1.8, 2.4, [659.3, 1318.5, 1977.8]),
            (2.4, 3.0, [740.0, 1480.0, 2220.0]),
            (3.0, 3.6, [830.6, 1661.2, 2491.8]),
            (3.6, 4.0, [880.0, 1760.0, 2640.0]),
        ],
        duration,
        rate,
    )
    song_gamma = _build_song(
        [
            (0.0, 1.0, [1100.0, 2200.0]),
            (1.0, 2.0, [950.0, 1900.0]),
            (2.0, 3.0, [820.0, 1640.0]),
            (3.0, 4.0, [710.0, 1420.0]),
        ],
        duration,
        rate,
    )

    write_wav(song_alpha, rate, library_dir / "song_alpha.wav")
    write_wav(song_beta, rate, library_dir / "song_beta.wav")
    write_wav(song_gamma, rate, library_dir / "song_gamma.wav")

    # 2. Index the entire directory into SQLite.
    indexed = index_directory(library_dir, repo)
    assert len(indexed) == 3
    assert all(item.ok and item.n_hashes > 0 for item in indexed)
    assert repo.count_tracks() == 3

    # 3. Cut a 1.8 s snippet starting at t = 1.0 s from song_beta,
    #    attenuate gain, and add background noise to simulate a real recording.
    offset_sec = 1.0
    snippet_sec = 1.8
    start = int(offset_sec * rate)
    end = int((offset_sec + snippet_sec) * rate)
    rng = np.random.default_rng(123)
    noisy_snippet = (
        0.5 * song_beta[start:end]
        + 0.03 * rng.standard_normal(end - start)
    ).astype(np.float32)

    query_path = tmp_path / "query_beta.wav"
    write_wav(noisy_snippet, rate, query_path)

    # 4. Recognize the snippet and verify song identity, confidence, and offset.
    matcher = Matcher(repo, tolerance=1)
    result = recognize_file(query_path, matcher)

    assert result.is_match
    assert result.best is not None
    assert result.best.title == "song_beta"
    assert result.best.confidence >= settings.match_min_confidence
    assert result.best.aligned_hashes >= 5
    assert result.best.offset_seconds == pytest.approx(offset_sec, abs=0.2)
    assert result.timings.total_ms > 0.0

    # 5. An unseen noise clip should not produce a match.
    unknown_path = tmp_path / "unknown.wav"
    write_wav(white_noise(duration=1.5, sample_rate=rate, seed=99), rate, unknown_path)
    unknown_result = recognize_file(unknown_path, matcher)
    assert not unknown_result.is_match
