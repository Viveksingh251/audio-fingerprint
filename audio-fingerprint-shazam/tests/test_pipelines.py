"""Integration tests for the indexing and recognition pipelines."""

from __future__ import annotations

from afshazam.config import get_settings
from afshazam.database.repository import FingerprintRepository
from afshazam.pipelines.index_pipeline import (
    compute_file_hash,
    index_directory,
    index_file,
    index_samples,
)
from afshazam.pipelines.recognize_pipeline import recognize_file, recognize_samples


def test_compute_file_hash_stable(tmp_path) -> None:
    a = tmp_path / "a.bin"
    b = tmp_path / "b.bin"
    a.write_bytes(b"data")
    b.write_bytes(b"data")
    assert compute_file_hash(a) == compute_file_hash(b)
    assert len(compute_file_hash(a)) == 64  # sha256 hex


def test_index_file_and_recognize_file(repo: FingerprintRepository, wav_files) -> None:
    result = index_file(wav_files[0], repo)
    assert result.ok and not result.deduplicated
    assert result.n_hashes > 0

    from afshazam.matching.matcher import Matcher

    output = recognize_file(str(wav_files[0]), Matcher(repo))
    assert output.is_match
    assert output.best is not None
    assert output.best.title == "song_a"


def test_index_file_deduplicates(repo: FingerprintRepository, wav_files) -> None:
    first = index_file(wav_files[0], repo)
    second = index_file(wav_files[0], repo)
    assert not first.deduplicated
    assert second.deduplicated
    assert second.track_id == first.track_id


def test_index_directory_skips_failures(repo: FingerprintRepository, wav_files, tmp_path) -> None:
    (tmp_path / "broken.wav").write_bytes(b"garbage not audio")
    (tmp_path / "notes.txt").write_text("ignored")
    for p in wav_files:
        (tmp_path / p.name).write_bytes(p.read_bytes())

    results = index_directory(tmp_path, repo)
    names = {r.path.name for r in results}
    assert "notes.txt" not in names            # unsupported suffix skipped silently
    assert any(not r.ok for r in results)      # broken.wav reported as failure
    assert any(r.ok for r in results)          # song_a/song_b indexed


def test_index_samples(repo: FingerprintRepository, sine_440) -> None:
    settings = get_settings()
    result = index_samples(sine_440, settings.sample_rate, "Synthetic", repo)
    assert result.track_id > 0
    assert result.n_hashes > 0
    track = repo.get_track(result.track_id)
    assert track is not None
    assert track.title == "Synthetic"


def test_recognize_samples_unindexed(repo: FingerprintRepository, sine_440) -> None:
    from afshazam.matching.matcher import Matcher

    output = recognize_samples(sine_440, get_settings().sample_rate, Matcher(repo))
    assert not output.is_match
