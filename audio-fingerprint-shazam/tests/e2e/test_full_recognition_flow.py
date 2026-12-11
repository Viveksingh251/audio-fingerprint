"""End-to-end tests: index a library from WAV files, then recognize queries.

Exercises the complete public surface (files on disk → repository → matcher)
with both synthetic songs and robustness-distorted queries. API-endpoint
coverage lives in ``tests/e2e/test_full_recognition_flow.py`` too, marked
``api``.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.e2e

from afshazam.config import get_settings
from afshazam.pipelines.index_pipeline import index_directory
from afshazam.pipelines.recognize_pipeline import recognize_file, recognize_samples
from tests.utils import audio_generator as agen

SONGS = {"song_crimson.wav": 392.0, "song_azure.wav": 523.25, "song_jade.wav": 659.26}


@pytest.fixture(scope="module")
def indexed_library(tmp_path_factory, repo_module):
    """Module-scoped: write a 3-song library and index it once."""
    settings = get_settings()
    lib_dir = tmp_path_factory.mktemp("library")
    for name, freq in SONGS.items():
        agen.write_wav(agen.sine_wave(freq, 6.0, settings.sample_rate),
                       settings.sample_rate, lib_dir / name)
    from afshazam.database.repository import FingerprintRepository

    repo = FingerprintRepository()
    repo.wipe()
    results = index_directory(lib_dir, repo)
    assert all(r.ok for r in results)
    return lib_dir, repo


@pytest.fixture(scope="module")
def repo_module():
    """Module-scoped repository bound to the session SQLite DB."""
    from afshazam.database.session import create_all, dispose

    dispose()
    create_all()
    yield
    dispose()


class TestFullFlow:
    def test_every_song_recognizes_from_clean_snippet(self, indexed_library):
        lib_dir, _repo = indexed_library
        settings = get_settings()
        for name, freq in SONGS.items():
            snippet = agen.sine_wave(freq, 2.5, settings.sample_rate)
            query_path = agen.write_wav(snippet, settings.sample_rate,
                                        lib_dir.parent / "queries" / f"q_{name}")
            out = recognize_file(query_path)
            assert out.best is not None, f"{name}: no recognition result"
            assert out.best.confidence >= 0.35, (
                f"{name}: low confidence {out.best.confidence:.2f}"
            )
            assert out.is_match, f"{name}: below confidence threshold"

    def test_query_snippet_offset_is_sane(self, indexed_library):
        lib_dir, _repo = indexed_library
        settings = get_settings()
        song = agen.sine_wave(next(iter(SONGS.values())), 6.0, settings.sample_rate)
        snippet = song[int(2.0 * settings.sample_rate):int(4.5 * settings.sample_rate)]
        path = agen.write_wav(snippet, settings.sample_rate,
                              lib_dir.parent / "queries" / "q_offset.wav")
        out = recognize_file(path)
        assert out.best is not None, "no match for offset query"
        assert out.best.offset_seconds >= 0.0
        # Allow generous slop: window/hop discretization plus tone symmetry.
        assert out.best.offset_seconds < 6.0, (
            f"implausible offset {out.best.offset_seconds:.2f}s for a 6 s song"
        )

    def test_noisy_e2e_query(self, indexed_library):
        lib_dir, _repo = indexed_library
        settings = get_settings()
        noisy = agen.add_white_noise(
            agen.sine_wave(list(SONGS.values())[1], 3.0, settings.sample_rate),
            snr_db=8.0, seed=5)
        path = agen.write_wav(noisy, settings.sample_rate,
                              lib_dir.parent / "queries" / "q_noisy.wav")
        out = recognize_file(path)
        assert out.best is not None
        assert out.best.confidence > 0.0

    def test_unknown_query_returns_no_confident_match(self, indexed_library):
        lib_dir, _repo = indexed_library
        settings = get_settings()
        path = agen.write_wav(agen.white_noise(3.0, settings.sample_rate, seed=31),
                              settings.sample_rate,
                              lib_dir.parent / "queries" / "q_unknown.wav")
        out = recognize_file(path)
        assert not out.is_match, f"noise confidently matched {out.best}"

    def test_reindex_same_library_is_idempotent(self, indexed_library):
        lib_dir, repo = indexed_library
        before = repo.count_tracks()
        results = index_directory(lib_dir, repo)
        assert all(r.deduplicated for r in results)
        assert repo.count_tracks() == before

    def test_multiple_queries_in_sequence_stable(self, indexed_library):
        """Repeating the same query must give the same answer (no state leak)."""
        _lib_dir, _repo = indexed_library
        settings = get_settings()
        snippet = agen.sine_wave(list(SONGS.values())[2], 2.0, settings.sample_rate)
        titles = []
        for _ in range(3):
            out = recognize_samples(snippet, settings.sample_rate)
            titles.append(out.best.title if out.best else None)
        assert titles[0] == titles[1] == titles[2]
