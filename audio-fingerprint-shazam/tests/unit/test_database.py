"""Unit tests: database operations (SQLAlchemy repository + in-memory store).

Every test runs against the throwaway SQLite database wired up in conftest
(``repo`` fixture wipes it per test).
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit

from afshazam.database.repository import (
    FingerprintRepository,
    InMemoryFingerprintStore,
)


def _hash_rows(n=50, offset_base=0):
    return [(1000 + i, offset_base + i, None) for i in range(n)]


class TestRepositoryTracks:
    def test_add_and_get_track(self, repo: FingerprintRepository):
        track_id = repo.add_track(title="Song", artist="Artist", album="Album",
                                  duration_seconds=123.5)
        track = repo.get_track(track_id)
        assert track is not None
        assert track.title == "Song"
        assert track.artist == "Artist"
        assert track.duration_seconds == pytest.approx(123.5)

    def test_get_missing_track(self, repo):
        assert repo.get_track(99999) is None

    def test_list_tracks(self, repo):
        for i in range(3):
            repo.add_track(title=f"T{i}")
        assert repo.count_tracks() == 3
        titles = [t.title for t in repo.list_tracks()]
        assert titles == ["T0", "T1", "T2"]

    def test_list_tracks_pagination(self, repo):
        for i in range(5):
            repo.add_track(title=f"T{i}")
        page = repo.list_tracks(limit=2, offset=1)
        assert [t.title for t in page] == ["T1", "T2"]

    def test_find_track_by_file_hash(self, repo):
        repo.add_track(title="Hashed", file_hash="abc123")
        assert repo.find_track_by_file_hash("abc123") is not None
        assert repo.find_track_by_file_hash("missing") is None

    def test_delete_track_cascades_hashes(self, repo):
        track_id = repo.add_track(title="Doomed")
        repo.add_hashes(track_id, _hash_rows(10))
        assert repo.count_hashes_for_track(track_id) == 10
        assert repo.delete_track(track_id) is True
        assert repo.get_track(track_id) is None
        assert repo.count_hashes_for_track(track_id) == 0

    def test_delete_missing_track(self, repo):
        assert repo.delete_track(424242) is False

    def test_wipe(self, repo):
        track_id = repo.add_track(title="Temp")
        repo.add_hashes(track_id, _hash_rows(5))
        repo.wipe()
        assert repo.count_tracks() == 0


class TestRepositoryHashes:
    def test_add_and_count(self, repo):
        track_id = repo.add_track(title="H")
        inserted = repo.add_hashes(track_id, _hash_rows(25))
        assert inserted == 25
        assert repo.count_hashes_for_track(track_id) == 25

    def test_add_empty(self, repo):
        track_id = repo.add_track(title="H")
        assert repo.add_hashes(track_id, []) == 0

    def test_bulk_insert_large(self, repo):
        track_id = repo.add_track(title="Bulk")
        inserted = repo.add_hashes(track_id, _hash_rows(700))
        assert inserted == 700  # exercises chunking past the 300-row SQLite cap

    def test_duplicate_rows_ignored(self, repo):
        track_id = repo.add_track(title="Dup")
        rows = [(7, 0, None), (7, 0, None)]
        first = repo.add_hashes(track_id, rows)
        second = repo.add_hashes(track_id, rows)
        assert first == 1
        assert second == 0  # ON CONFLICT DO NOTHING

    def test_accepts_hash_objects(self, repo):
        from afshazam.fingerprint.hashing import Hash

        track_id = repo.add_track(title="Obj")
        n = repo.add_hashes(track_id, [Hash(value=99, anchor_frame=3, song_id=track_id)])
        assert n == 1

    def test_invalid_batch_size(self, repo):
        track_id = repo.add_track(title="B")
        with pytest.raises(ValueError, match="batch_size"):
            repo.add_hashes(track_id, _hash_rows(1), batch_size=0)


class TestRepositoryLookup:
    def test_lookup_single(self, repo):
        track_id = repo.add_track(title="L")
        repo.add_hashes(track_id, [(42, 10, None)])
        hits = repo.lookup_hashes([42])
        assert hits == {42: [(track_id, 10)]}

    def test_lookup_multiple_tracks_same_hash(self, repo):
        t1 = repo.add_track(title="A")
        t2 = repo.add_track(title="B")
        repo.add_hashes(t1, [(42, 0, None)])
        repo.add_hashes(t2, [(42, 7, None)])
        hits = repo.lookup_hashes([42])
        assert sorted(hits[42]) == [(t1, 0), (t2, 7)]

    def test_lookup_missing_and_empty(self, repo):
        assert repo.lookup_hashes([123456]) == {}
        assert repo.lookup_hashes([]) == {}

    def test_lookup_order_insensitive_dedup(self, repo):
        track_id = repo.add_track(title="O")
        repo.add_hashes(track_id, [(1, 0, None), (2, 1, None)])
        hits = repo.lookup_hashes([2, 1, 1, 2])
        assert set(hits) == {1, 2}

    def test_lookup_max_candidates_cap(self, repo):
        track_id = repo.add_track(title="Cap")
        repo.add_hashes(track_id, [(h, i, None) for i, h in enumerate(range(1000, 1100))])
        hits = repo.lookup_hashes(list(range(1000, 1100)), max_candidates=10)
        total = sum(len(v) for v in hits.values())
        assert total <= 10, "cap must limit total candidate rows"


class TestInMemoryStore:
    def test_protocol_parity_with_repository(self):
        """The in-memory store must satisfy the same FingerprintStore protocol."""
        from afshazam.database.repository import FingerprintStore

        store = InMemoryFingerprintStore()
        assert isinstance(store, FingerprintStore)

    def test_crud_flow(self):
        store = InMemoryFingerprintStore()
        track_id = store.add_track(title="M")
        assert store.get_track(track_id).title == "M"
        store.add_hashes(track_id, [(5, 0, None), (6, 1, None)])
        assert store.count_hashes_for_track(track_id) == 2
        assert store.lookup_hashes([5]) == {5: [(track_id, 0)]}
        assert store.delete_track(track_id) is True
        assert store.lookup_hashes([5]) == {}

    def test_unknown_track_raises(self):
        store = InMemoryFingerprintStore()
        with pytest.raises(KeyError):
            store.add_hashes(123, [(1, 0, None)])
