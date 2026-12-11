"""Optional LSH-style bucketed hash index for very large fingerprint tables.

Motivation
----------
The exact inverted index (``hash → [(track_id, offset), ...]`` rows) is O(1)
per lookup and always correct, but for catalogs in the millions-of-songs
range the table becomes memory/page-cache bound: every query hash does a B-tree
point lookup and cold pages dominate.

LSH approximation
-----------------
This module offers an *optional* approximate lookup layer: hash values are
split into ``n_buckets`` by their high bits, and a query hash only examines
its own bucket plus (optionally) a ``probes``-wide neighborhood. Misses that
would land in un-probed buckets are dropped, trading a small recall loss
(hash pairs differing only in low-order bits still collide exactly; pairs
straddling a bucket boundary lose one side) for cache-friendly, bounded
query footprints.

In practice, because fingerprints are exact 56-bit hashes (not embeddings),
plain bucketing is "lossless by construction" for the bucketed subset — the
recall loss is only from *not probing* neighbors. Set ``probes=1`` for exact
recall within the sharded subset, or leave it at 0 for the fast approximate
mode. This is intended as a large-catalog accelerator, not a default.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

__all__ = ["BucketedHashIndex", "estimate_bucket_shards"]


@dataclass(frozen=True, slots=True)
class BucketedHashIndex:
    """In-memory LSH-style bucket index over exact fingerprint hashes.

    Built by the caller from the persistent store when the exact table is
    too large to scan per query. Values map to ``(track_id, offset)`` hits.
    """

    n_buckets: int = 256
    probes: int = 0  # extra neighbor buckets to probe (0 = strict bucket only)

    def __post_init__(self) -> None:
        if self.n_buckets < 1:
            raise ValueError(f"n_buckets must be positive, got {self.n_buckets}")
        if self.probes < 0:
            raise ValueError(f"probes must be non-negative, got {self.probes}")

    def bucket_of(self, hash_value: int) -> int:
        """Deterministic bucket assignment (stable across rebuilds)."""
        digest = hashlib.blake2b(hash_value.to_bytes(8, "little"), digest_size=8)
        return int.from_bytes(digest.digest(), "little") % self.n_buckets

    def build(self, rows: Iterable[tuple[int, int, int]]) -> dict[int, dict[int, list[tuple[int, int]]]]:
        """Build the bucket structure from ``(hash, track_id, offset)`` rows.

        Returns:
            ``{bucket_id: {hash_value: [(track_id, offset), ...]}}``.
        """
        buckets: dict[int, dict[int, list[tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
        for hash_value, track_id, offset in rows:
            buckets[self.bucket_of(hash_value)][hash_value].append((track_id, offset))
        return {b: dict(h) for b, h in buckets.items()}

    def probe_buckets(self, hash_value: int) -> Iterator[int]:
        """Bucket IDs to examine for ``hash_value`` (own bucket ± ``probes``)."""
        own = self.bucket_of(hash_value)
        for delta in range(-self.probes, self.probes + 1):
            yield (own + delta) % self.n_buckets

    def lookup(
        self,
        buckets: dict[int, dict[int, list[tuple[int, int]]]],
        hash_values: Iterable[int],
        *,
        max_hits_per_hash: int = 10_000,
    ) -> dict[int, list[tuple[int, int]]]:
        """LSH lookup: ``{hash_value: [(track_id, offset), ...]}``.

        Approximate when ``probes=0``: hashes whose bucket assignment keeps
        them isolated are returned exactly, so any loss comes only from the
        persistent store's rows that were *excluded* at build time — callers
        control which rows are loaded.
        """
        out: dict[int, list[tuple[int, int]]] = {}
        for h in hash_values:
            hits: list[tuple[int, int]] = []
            for b in self.probe_buckets(h):
                table = buckets.get(b)
                if table is None:
                    continue
                found = table.get(h)
                if found:
                    hits.extend(found)
                    if len(hits) >= max_hits_per_hash:
                        break
            if hits:
                out[h] = hits
        return out


def estimate_bucket_shards(total_rows: int, target_rows_per_bucket: int = 25_000) -> int:
    """Suggest ``n_buckets`` so each bucket holds ~``target_rows_per_bucket`` rows."""
    if total_rows <= 0 or target_rows_per_bucket <= 0:
        return 1
    return max(1, min(65_536, -(-total_rows // target_rows_per_bucket)))
