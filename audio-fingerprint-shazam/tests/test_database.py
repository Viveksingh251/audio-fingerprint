"""Integration tests for the database, DAO, cache, and migrations layer."""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine, inspect, text

from afshazam.config import get_settings
from afshazam.database import (
    FingerprintRepository,
    FingerprintStore,
    InMemoryFingerprintStore,
    init_db,
    run_migrations,
    session_scope,
)
from afshazam.fingerprint.hashing import Hash
from afshazam.matching.matcher import Matcher
from afshazam.pipelines.index_pipeline import index_samples
from afshazam.pipelines.recognize_pipeline import recognize_samples


@pytest.fixture()
def sample_hashes() -> list[Hash]:
    return [Hash(value=i * 1000, anchor_frame=i * 5) for i in range(20)]


def test_add_and_get_track(repo: FingerprintRepository) -> None:
    track_id = repo.add_track(
        title="Test Song",
        artist="Tester",
        source_path="music/test.wav",
        duration_seconds=180.0,
    )
    track = repo.get_track(track_id)
    assert track is not None
    assert track.title == "Test Song"
    assert track.artist == "Tester"
    assert track.file_path == "music/test.wav"
    assert track.duration == 180.0
    assert repo.get_tracks_by_ids([track_id])[track_id].title == "Test Song"


def test_add_hashes_bulk_and_duplicate_skip(repo: FingerprintRepository) -> None:
    track_id = repo.add_track(title="Bulk Song")
    # Exceed SQLite per-statement chunk size (300) and include duplicates + tuples.
    many = [Hash(value=i * 100 + 7, anchor_frame=i) for i in range(1200)]
    inserted_first = repo.add_hashes(track_id, many)
    assert inserted_first == 1200
    assert repo.count_hashes_for_track(track_id) == 1200

    # Re-inserting overlapping tuple entries skips existing (hash, track_id, offset).
    overlap = [(many[0].value, many[0].anchor_frame, track_id), (999_999_999, 5, track_id)]
    inserted_second = repo.add_hashes(track_id, overlap)
    assert inserted_second == 1
    assert repo.count_hashes_for_track(track_id) == 1201


def test_lookup_hashes_across_tracks_and_cap(repo: FingerprintRepository) -> None:
    t1 = repo.add_track(title="Song 1")
    t2 = repo.add_track(title="Song 2")
    repo.add_hashes(t1, [Hash(100, 10), Hash(200, 20)])
    repo.add_hashes(t2, [Hash(100, 50), Hash(300, 60)])

    results = repo.lookup_hashes([100, 200, 300, 404])
    assert set(results) == {100, 200, 300}
    assert set(results[100]) == {(t1, 10), (t2, 50)}
    assert results[200] == [(t1, 20)]
    assert results[300] == [(t2, 60)]

    capped = repo.lookup_hashes([100, 200, 300], max_candidates=2)
    assert sum(len(v) for v in capped.values()) == 2


def test_lookup_uses_covering_hash_index(repo: FingerprintRepository, sample_hashes: list[Hash]) -> None:
    track_id = repo.add_track(title="Indexed")
    repo.add_hashes(track_id, sample_hashes)

    with session_scope() as session:
        if session.bind is not None and session.bind.dialect.name == "sqlite":
            plan_rows = session.execute(
                text(
                    "EXPLAIN QUERY PLAN "
                    "SELECT hash, track_id, offset FROM fingerprints WHERE hash IN (0, 1000)"
                )
            ).fetchall()
            plan_text = " ".join(str(r) for r in plan_rows).upper()
            assert "IX_FINGERPRINTS_HASH" in plan_text
            assert "COVERING INDEX" in plan_text


def test_lookup_unknown_hash_returns_empty(repo: FingerprintRepository) -> None:
    assert repo.lookup_hashes([999999]) == {}


def test_dedup_by_file_hash(repo: FingerprintRepository) -> None:
    tid = repo.add_track(title="Dup", file_hash="abc123")
    found = repo.find_track_by_file_hash("abc123")
    assert found is not None and found.id == tid
    assert repo.find_track_by_file_hash("nope") is None


def test_delete_track_cascades(repo: FingerprintRepository, sample_hashes: list[Hash]) -> None:
    track_id = repo.add_track(title="Doomed")
    repo.add_hashes(track_id, sample_hashes)
    assert repo.delete_track(track_id)
    assert repo.get_track(track_id) is None
    assert repo.count_hashes_for_track(track_id) == 0
    assert not repo.delete_track(track_id)


def test_wipe(repo: FingerprintRepository) -> None:
    repo.add_track(title="Temp")
    repo.wipe()
    assert repo.count_tracks() == 0


def test_list_tracks_pagination(repo: FingerprintRepository) -> None:
    for i in range(5):
        repo.add_track(title=f"Song {i}")
    page = repo.list_tracks(limit=2, offset=1)
    assert [t.title for t in page] == ["Song 1", "Song 2"]


def test_in_memory_store_protocol_and_matcher(song_and_snippet) -> None:
    store = InMemoryFingerprintStore()
    assert isinstance(store, FingerprintStore)
    assert isinstance(FingerprintRepository(), FingerprintStore)

    song, snippet = song_and_snippet
    settings = get_settings()
    indexed = index_samples(song, settings.sample_rate, "RAM Song", repo=store)
    assert store.count_tracks() == 1
    assert store.count_hashes_for_track(indexed.track_id) == indexed.n_hashes

    # Duplicate insert returns 0 newly inserted rows.
    assert store.add_hashes(indexed.track_id, [(12345, 7)]) == 1
    assert store.add_hashes(indexed.track_id, [(12345, 7)]) == 0

    output = recognize_samples(snippet, settings.sample_rate, Matcher(store))
    assert output.is_match
    assert output.best is not None and output.best.title == "RAM Song"

    assert store.delete_track(indexed.track_id)
    assert store.count_tracks() == 0
    assert store.lookup_hashes([12345]) == {}


def test_alembic_migrations_create_schema_and_indexes(tmp_path) -> None:
    db_file = tmp_path / "nested" / "migrated.db"
    url = f"sqlite:///{db_file}"
    run_migrations("head", database_url=url)
    # Re-running is idempotent.
    init_db(use_migrations=True, database_url=url)

    engine = create_engine(url)
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        assert {"tracks", "fingerprints", "alembic_version"} <= tables
        idx_names = {idx["name"] for idx in inspector.get_indexes("fingerprints")}
        assert {"ix_fingerprints_hash", "ix_fingerprints_track"} <= idx_names
    finally:
        engine.dispose()
