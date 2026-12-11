"""Matching: query hashes → time-aligned Δt voting → ranked track matches.

Algorithm (Wang 2003 / Dejavu style):
  1. Look up every query hash in the store/cache → candidate ``(track_id, offset)`` pairs.
  2. Compute ``Δt = time_offset_in_db − time_offset_in_query`` for every hit.
  3. Group by ``track_id`` and build a vectorized ``Δt`` histogram using NumPy
     sorting + run-length encoding.
  4. Score each candidate track by its strongest ``Δt`` peak (summed over
     ``[Δt - tolerance, Δt + tolerance]`` when ``tolerance > 0``).
  5. Return top-K ranked matches with confidence scores and stage timings.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ..config import get_settings
from ..database.cache import HashCache
from ..database.repository import FingerprintRepository, FingerprintStore
from ..logging_setup import get_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..fingerprint.hashing import Hash

    QueryHash = Hash | tuple[int, int] | tuple[int, int, int | None]

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class MatchTimings:
    """Wall-clock timing breakdown (in milliseconds) for a match query."""

    lookup_ms: float = 0.0
    vote_ms: float = 0.0
    total_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class MatchResult:
    """One ranked candidate from a recognition query."""

    track_id: int
    title: str
    artist: str | None
    confidence: float          # [0, 1]
    aligned_hashes: int        # votes for the winning (track, Δt) window
    offset_frames: int         # where in the track the query aligns
    offset_seconds: float      # same, in seconds


@dataclass(frozen=True, slots=True)
class RecognitionOutput:
    """Full response for a query, including non-matches and stage timings."""

    matches: list[MatchResult]   # top K, best first
    query_hashes: int            # hashes generated from the query
    matched_hashes: int          # query hashes found anywhere in the db
    duration_seconds: float      # query duration
    min_confidence: float | None = None
    timings: MatchTimings = field(default_factory=MatchTimings)

    @property
    def is_match(self) -> bool:
        """True if the best match clears the configured confidence threshold."""
        threshold = (
            get_settings().match_min_confidence
            if self.min_confidence is None
            else self.min_confidence
        )
        return bool(self.matches) and self.matches[0].confidence >= threshold

    @property
    def best(self) -> MatchResult | None:
        return self.matches[0] if self.matches else None


def _build_hit_arrays(
    grouped_anchors: dict[int, list[int]],
    lookup: dict[int, list[tuple[int, int]]],
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized expansion of ``(track_id, db_offset - query_offset)`` hits."""
    scalar_tids: list[int] = []
    scalar_dts: list[int] = []
    chunk_tids: list[np.ndarray] = []
    chunk_dts: list[np.ndarray] = []

    for h, hits in lookup.items():
        if not hits:
            continue
        q_anchors = grouped_anchors.get(h)
        if not q_anchors:
            continue
        if len(hits) == 1 and len(q_anchors) == 1:
            tid, db_off = hits[0]
            scalar_tids.append(tid)
            scalar_dts.append(db_off - q_anchors[0])
        else:
            pairs = np.asarray(hits, dtype=np.int64)
            q_arr = np.asarray(q_anchors, dtype=np.int64)
            dt_mat = pairs[:, 1:2] - q_arr[None, :]
            tid_mat = np.broadcast_to(pairs[:, 0:1], dt_mat.shape)
            chunk_tids.append(tid_mat.ravel())
            chunk_dts.append(dt_mat.ravel())

    if scalar_tids:
        chunk_tids.append(np.asarray(scalar_tids, dtype=np.int64))
        chunk_dts.append(np.asarray(scalar_dts, dtype=np.int64))

    if not chunk_tids:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if len(chunk_tids) == 1:
        return chunk_tids[0], chunk_dts[0]
    return np.concatenate(chunk_tids), np.concatenate(chunk_dts)


def _window_vote_sums(
    uniq_tids: np.ndarray,
    uniq_dts: np.ndarray,
    counts: np.ndarray,
    tolerance: int,
) -> np.ndarray:
    """Compute sliding ``[dt - tolerance, dt + tolerance]`` vote sums per track."""
    prefix = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(counts, dtype=np.int64)))

    is_new_track = np.empty(uniq_tids.size, dtype=bool)
    is_new_track[0] = True
    is_new_track[1:] = uniq_tids[1:] != uniq_tids[:-1]

    dense_tid = np.cumsum(is_new_track) - 1
    n_tracks = int(dense_tid[-1]) + 1
    dt_min = int(uniq_dts.min())
    dt_max = int(uniq_dts.max())
    stride = (dt_max - dt_min) + 2 * tolerance + 2

    # Offset each track's Δt axis by ``dense_tid * stride`` so a single global
    # searchsorted handles all tracks without cross-track bleed.
    if n_tracks * stride < (1 << 62):
        shifted = dense_tid * stride + (uniq_dts - dt_min)
        left = np.searchsorted(shifted, shifted - tolerance, side="left")
        right = np.searchsorted(shifted, shifted + tolerance, side="right")
        return prefix[right] - prefix[left]

    # Overflow-safe fallback for astronomical Δt spans.
    track_starts = np.flatnonzero(is_new_track)
    track_ends = np.append(track_starts[1:], uniq_tids.size)
    scores = np.empty(uniq_tids.size, dtype=np.int64)
    for lo, hi in zip(track_starts, track_ends, strict=True):
        d = uniq_dts[lo:hi]
        left = np.searchsorted(d, d - tolerance, side="left") + lo
        right = np.searchsorted(d, d + tolerance, side="right") + lo
        scores[lo:hi] = prefix[right] - prefix[left]
    return scores


def _score_time_deltas(
    all_tids: np.ndarray,
    all_dts: np.ndarray,
    tolerance: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(track_ids, aligned_scores, best_deltas)`` ranked by score descending."""
    if all_tids.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty

    order = np.lexsort((all_dts, all_tids))
    tids_s = all_tids[order]
    dts_s = all_dts[order]

    is_new_pair = np.empty(tids_s.size, dtype=bool)
    is_new_pair[0] = True
    is_new_pair[1:] = (tids_s[1:] != tids_s[:-1]) | (dts_s[1:] != dts_s[:-1])
    starts = np.flatnonzero(is_new_pair)

    uniq_tids = tids_s[starts]
    uniq_dts = dts_s[starts]
    counts = np.diff(np.append(starts, tids_s.size))

    scores = (
        counts
        if tolerance == 0
        else _window_vote_sums(uniq_tids, uniq_dts, counts, tolerance)
    )

    # Pick each track's highest-scoring Δt (ties broken deterministically by smallest Δt).
    best_order = np.lexsort((uniq_dts, -scores, uniq_tids))
    sorted_tids = uniq_tids[best_order]
    first_per_track = np.empty(sorted_tids.size, dtype=bool)
    first_per_track[0] = True
    first_per_track[1:] = sorted_tids[1:] != sorted_tids[:-1]
    winner_idx = best_order[first_per_track]

    win_tids = uniq_tids[winner_idx]
    win_scores = scores[winner_idx]
    win_dts = uniq_dts[winner_idx]

    rank_order = np.lexsort((win_tids, -win_scores))
    return win_tids[rank_order], win_scores[rank_order], win_dts[rank_order]


class Matcher:
    """Scores query fingerprint hashes against a :class:`FingerprintStore`."""

    def __init__(
        self,
        repository: FingerprintStore | None = None,
        *,
        tolerance: int | None = None,
        min_confidence: float | None = None,
        min_aligned_hashes: int | None = None,
    ) -> None:
        settings = get_settings()
        self.repo: FingerprintStore = repository or FingerprintRepository()
        self.cache = HashCache()
        self.tolerance = settings.match_delta_tolerance if tolerance is None else int(tolerance)
        self.min_confidence = (
            settings.match_min_confidence if min_confidence is None else float(min_confidence)
        )
        self.min_aligned_hashes = (
            settings.match_min_aligned_hashes
            if min_aligned_hashes is None
            else int(min_aligned_hashes)
        )
        if self.tolerance < 0:
            raise ValueError(f"tolerance must be non-negative, got {self.tolerance}")
        if not (0.0 <= self.min_confidence <= 1.0):
            raise ValueError(
                f"min_confidence must be in [0, 1], got {self.min_confidence}"
            )
        if self.min_aligned_hashes <= 0:
            raise ValueError(
                f"min_aligned_hashes must be positive, got {self.min_aligned_hashes}"
            )

    def _fetch_tracks(self, track_ids: Sequence[int]) -> dict[int, Any]:
        if hasattr(self.repo, "get_tracks_by_ids"):
            return self.repo.get_tracks_by_ids(track_ids)  # type: ignore[no-any-return]
        return {t.id: t for t in self.repo.list_tracks(limit=10_000)}

    def match(
        self,
        hashes: Sequence[QueryHash],
        query_duration: float = 0.0,
        top_n: int = 3,
        *,
        top_k: int | None = None,
        tolerance: int | None = None,
        min_confidence: float | None = None,
        min_aligned_hashes: int | None = None,
        require_confident: bool = False,
    ) -> RecognitionOutput:
        """Match query hashes against indexed tracks using time-delta histogram voting.

        Args:
            hashes: Query :class:`Hash` sequence or ``(hash, time_offset[, song_id])``
                tuples generated from the query recording.
            query_duration: Query duration in seconds (for reporting).
            top_n: Maximum ranked matches to return (kept for compatibility).
            top_k: Optional override for ``top_n``.
            tolerance: Allowed frame jitter ``±tolerance`` around the Δt histogram
                peak (default: ``self.tolerance`` / ``settings.match_delta_tolerance``).
            min_confidence: Confidence threshold in ``[0, 1]`` for ``is_match``
                (default: ``self.min_confidence``).
            min_aligned_hashes: Minimum aligned hash count for a candidate track
                to be included (default: ``self.min_aligned_hashes``).
            require_confident: If ``True``, also drop candidates below
                ``min_confidence`` from ``RecognitionOutput.matches``.

        Returns:
            :class:`RecognitionOutput` with ranked matches and stage timings.
        """
        t_start = time.perf_counter()
        settings = get_settings()
        hop_seconds = settings.hop_length / settings.sample_rate

        k = top_n if top_k is None else int(top_k)
        tol = self.tolerance if tolerance is None else int(tolerance)
        min_conf = self.min_confidence if min_confidence is None else float(min_confidence)
        min_votes = (
            self.min_aligned_hashes if min_aligned_hashes is None else int(min_aligned_hashes)
        )
        if k < 0:
            raise ValueError(f"top_k must be non-negative, got {k}")
        if tol < 0:
            raise ValueError(f"tolerance must be non-negative, got {tol}")
        if not (0.0 <= min_conf <= 1.0):
            raise ValueError(f"min_confidence must be in [0, 1], got {min_conf}")
        if min_votes <= 0:
            raise ValueError(f"min_aligned_hashes must be positive, got {min_votes}")

        if not hashes or k == 0:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return RecognitionOutput(
                matches=[],
                query_hashes=len(hashes),
                matched_hashes=0,
                duration_seconds=query_duration,
                min_confidence=min_conf,
                timings=MatchTimings(total_ms=total_ms),
            )

        grouped_anchors: dict[int, list[int]] = defaultdict(list)
        total_query_hashes = 0
        for item in hashes:
            if isinstance(item, tuple):
                val, anchor = int(item[0]), int(item[1])
            else:
                val, anchor = int(item.value), int(item.anchor_frame)
            grouped_anchors[val].append(anchor)
            total_query_hashes += 1

        # 1) Lookup: cache first, store for misses.
        t_lookup0 = time.perf_counter()
        unique_values = list(grouped_anchors)
        cached, misses = self.cache.get_many_hashes(unique_values)
        db_hits = self.repo.lookup_hashes(misses)
        self.cache.store_many_hashes(db_hits)
        lookup = dict(cached)
        lookup.update(db_hits)
        lookup_ms = (time.perf_counter() - t_lookup0) * 1000.0

        matched_hashes = sum(
            len(grouped_anchors[v]) for v, hits in lookup.items() if hits
        )
        if matched_hashes == 0:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            timings = MatchTimings(lookup_ms=lookup_ms, vote_ms=0.0, total_ms=total_ms)
            logger.info(
                "No matching hashes found",
                extra={
                    "query_hashes": total_query_hashes,
                    "matched_hashes": 0,
                    "lookup_ms": round(lookup_ms, 3),
                    "total_ms": round(total_ms, 3),
                },
            )
            return RecognitionOutput(
                matches=[],
                query_hashes=total_query_hashes,
                matched_hashes=0,
                duration_seconds=query_duration,
                min_confidence=min_conf,
                timings=timings,
            )

        # 2) Vectorized Δt histogram + tolerance scoring.
        t_vote0 = time.perf_counter()
        all_tids, all_dts = _build_hit_arrays(grouped_anchors, lookup)
        win_tids, win_scores, win_dts = _score_time_deltas(all_tids, all_dts, tol)

        # Filter by minimum aligned hash votes before fetching track metadata.
        qualifying = win_scores >= min_votes
        cand_tids = win_tids[qualifying]
        cand_scores = win_scores[qualifying]
        cand_dts = win_dts[qualifying]
        vote_ms = (time.perf_counter() - t_vote0) * 1000.0

        # 3) Hydrate track metadata and build top-K results.
        top_tids = [int(tid) for tid in cand_tids[: k * 2]]
        tracks = self._fetch_tracks(top_tids) if top_tids else {}

        results: list[MatchResult] = []
        for tid_raw, score_raw, dt_raw in zip(cand_tids, cand_scores, cand_dts, strict=True):
            tid = int(tid_raw)
            track = tracks.get(tid)
            if track is None:
                continue
            score = int(score_raw)
            dt = int(dt_raw)
            confidence = min(score / matched_hashes, 1.0)
            if require_confident and confidence < min_conf:
                continue
            results.append(
                MatchResult(
                    track_id=tid,
                    title=track.title,
                    artist=track.artist,
                    confidence=confidence,
                    aligned_hashes=score,
                    offset_frames=dt,
                    offset_seconds=max(dt, 0) * hop_seconds,
                )
            )
            if len(results) >= k:
                break

        total_ms = (time.perf_counter() - t_start) * 1000.0
        timings = MatchTimings(lookup_ms=lookup_ms, vote_ms=vote_ms, total_ms=total_ms)
        output = RecognitionOutput(
            matches=results,
            query_hashes=total_query_hashes,
            matched_hashes=matched_hashes,
            duration_seconds=query_duration,
            min_confidence=min_conf,
            timings=timings,
        )
        logger.info(
            "Match completed",
            extra={
                "query_hashes": total_query_hashes,
                "matched_hashes": matched_hashes,
                "hits": int(all_tids.size),
                "candidates": int(win_tids.size),
                "returned": len(results),
                "top_confidence": round(results[0].confidence, 4) if results else 0.0,
                "is_match": output.is_match,
                "lookup_ms": round(lookup_ms, 3),
                "vote_ms": round(vote_ms, 3),
                "total_ms": round(total_ms, 3),
            },
        )
        return output


__all__ = ["MatchResult", "MatchTimings", "Matcher", "RecognitionOutput"]
