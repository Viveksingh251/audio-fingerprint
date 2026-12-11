"""Integration tests: full indexing pipeline.

load song → generate fingerprints → store in database, including
deduplication and multi-song libraries.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration

from afshazam.config import get_settings
from afshazam.pipelines.index_pipeline import (
    compute_file_hash,
    index_directory,
    index_file,
)
from tests.utils import audio_generator as agen


@pytest.fixture()
def song_files(tmp_path):
    """Three distinct synthetic songs as WAV files."""
    settings = get_settings()
    specs = [("song_red.wav", 440.0), ("song_blue.wav", 550.0), ("song_green.wav", 660.0)]
    paths = []
    for name, freq in specs:
        paths.append(agen.write_wav(agen.sine_wave(freq, 5.0, settings.sample_rate),
                                    settings.sample_rate, tmp_path / name))
    return paths


class TestIndexFile:
    def test_index_creates_track_and_hashes(self, repo, song_files):
        result = index_file(song_files[0], repo)
        assert result.ok
        assert result.track_id > 0
        assert result.n_hashes > 0
        assert repo.count_hashes_for_track(result.track_id) == result.n_hashes
        assert repo.get_track(result.track_id).title == "song_red"

    def test_index_same_file_twice_deduplicates(self, repo, song_files):
        first = index_file(song_files[0], repo)
        second = index_file(song_files[0], repo)
        assert second.deduplicated is True
        assert second.track_id == first.track_id
        assert repo.count_tracks() == 1

    def test_index_corrupt_file_reports_failure_in_directory_mode(self, repo, tmp_path):
        bad = tmp_path / "bad.wav"
        bad.write_bytes(b"garbage" * 32)
        agen.write_wav(agen.sine_wave(440.0, 2.0, get_settings().sample_rate),
                              get_settings().sample_rate, tmp_path / "good.wav")
        results = index_directory(tmp_path, repo)
        by_name = {r.path.name: r for r in results}
        assert by_name["bad.wav"].ok is False
        assert by_name["bad.wav"].error
        assert by_name["good.wav"].ok is True

    def test_compute_file_hash_deterministic(self, song_files):
        assert compute_file_hash(song_files[0]) == compute_file_hash(song_files[0])
        assert compute_file_hash(song_files[0]) != compute_file_hash(song_files[1])


class TestIndexDirectory:
    def test_indexes_all_files(self, repo, song_files):
        results = index_directory(song_files[0].parent, repo)
        assert all(r.ok for r in results)
        assert repo.count_tracks() == 3

    def test_non_recursive_skips_subdirs(self, repo, tmp_path, song_files):
        sub = tmp_path / "sub"
        sub.mkdir()
        agen.write_wav(agen.sine_wave(700.0, 2.0, get_settings().sample_rate),
                       get_settings().sample_rate, sub / "nested.wav")
        results = index_directory(tmp_path, repo, recursive=False)
        assert all("nested" not in str(r.path) for r in results)
        assert repo.count_tracks() == 3

    def test_recursive_finds_subdirs(self, repo, tmp_path, song_files):
        sub = tmp_path / "sub"
        sub.mkdir()
        agen.write_wav(agen.sine_wave(700.0, 2.0, get_settings().sample_rate),
                       get_settings().sample_rate, sub / "nested.wav")
        index_directory(tmp_path, repo, recursive=True)
        assert repo.count_tracks() == 4

    def test_empty_directory(self, repo, tmp_path):
        (tmp_path / "empty").mkdir()
        assert index_directory(tmp_path / "empty", repo) == []

    def test_indexed_songs_are_recognizable(self, repo, song_files):
        """After indexing, a clean snippet of each song matches itself."""
        from afshazam.matching.matcher import Matcher
        from afshazam.pipelines.recognize_pipeline import recognize_samples

        settings = get_settings()
        index_directory(song_files[0].parent, repo)
        matcher = Matcher(repo)
        for path, freq in zip(song_files, (440.0, 550.0, 660.0), strict=True):
            snippet = agen.sine_wave(freq, 2.0, settings.sample_rate)
            out = recognize_samples(snippet, settings.sample_rate, matcher)
            assert out.best is not None, f"{path.name} not recognized"
            assert out.best.track_id == repo.find_track_by_file_hash(
                compute_file_hash(path)).id
