"""Offline indexing pipeline: files or directories → fingerprint database."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..database.repository import FingerprintRepository, FingerprintStore, IndexResult
from ..fingerprint.fingerprinter import fingerprint_file

if TYPE_CHECKING:
    from numpy import ndarray

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class IndexedFile:
    """Per-file result reported back to the caller (CLI/API/logs)."""

    path: Path
    track_id: int
    n_hashes: int
    deduplicated: bool
    ok: bool = True
    error: str | None = None


def compute_file_hash(path: Path) -> str:
    """SHA-256 of the file contents — used to skip duplicate indexing."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def index_file(path: str | Path, repo: FingerprintStore | None = None) -> IndexedFile:
    """Index a single audio file.

    Steps: load → fingerprint → insert track row → bulk-insert hashes.
    Files already indexed (same SHA-256) are skipped.

    Raises:
        Exception: Propagates load/fingerprint errors — the directory
            wrapper (:func:`index_directory`) catches per-file failures.
    """
    path = Path(path)
    repo = repo or FingerprintRepository()

    file_hash = compute_file_hash(path)
    existing = repo.find_track_by_file_hash(file_hash)
    if existing is not None:
        logger.info("Skipping %s — already indexed as track %d", path.name, existing.id)
        return IndexedFile(path=path, track_id=existing.id,
                           n_hashes=repo.count_hashes_for_track(existing.id),
                           deduplicated=True)

    result = fingerprint_file(path)
    # TODO: read ID3/vorbis metadata (mutagen) for title/artist/album.
    track_id = repo.add_track(
        title=path.stem,
        artist=None,
        album=None,
        source_path=str(path),
        file_hash=file_hash,
        duration_seconds=result.duration_seconds,
    )
    n_hashes = repo.add_hashes(track_id, result.hashes)
    logger.info("Indexed %s: %d hashes (track %d)", path.name, n_hashes, track_id)
    return IndexedFile(path=path, track_id=track_id, n_hashes=n_hashes, deduplicated=False)


def index_directory(directory: str | Path, repo: FingerprintStore | None = None,
                    recursive: bool = False,
                    workers: int | None = None) -> list[IndexedFile]:
    """Index every supported audio file in ``directory``.

    Individual failures are logged and skipped so one corrupt file cannot
    abort a bulk index.

    Fingerprinting is CPU-bound and embarrassingly parallel, so
    ``workers > 1`` fans file fingerprinting out to a process pool while a
    single thread serializes database writes (SQLite does not tolerate
    concurrent writers). Default ``workers=None`` runs sequentially, which
    is right for small libraries — multiprocessing has real process-spawn
    and IPC overhead.
    """
    directory = Path(directory)
    repo = repo or FingerprintRepository()
    pattern = "**/*" if recursive else "*"

    files = [
        item for item in sorted(directory.glob(pattern))
        if item.is_file() and item.suffix.lower() in
        {".wav", ".flac", ".aiff", ".mp3", ".ogg", ".m4a"}
    ]

    if workers and workers > 1 and len(files) > 1:
        return _index_parallel(files, repo, workers)

    results: list[IndexedFile] = []
    for item in files:
        try:
            results.append(index_file(item, repo))
        except Exception as exc:
            logger.exception("Failed to index %s", item)
            results.append(IndexedFile(path=item, track_id=-1, n_hashes=0,
                                       deduplicated=False, ok=False, error=str(exc)))
    return results


def _fingerprint_for_index(path: Path) -> tuple[Path, str, list[tuple[int, int, int | None]] | None, float]:
    """Worker entry point (module-level so it pickles on Windows).

    Returns ``(path, sha256, hash_tuples, duration)`` on success or
    ``(path, error_message, None, 0.0)`` on failure.
    """
    try:
        from ..fingerprint.fingerprinter import fingerprint_file

        result = fingerprint_file(path, mode="query")
        file_hash = compute_file_hash(path)
        tuples = [h.as_tuple() for h in result.hashes]
        return (path, file_hash, tuples, result.duration_seconds)
    except Exception:  # per-file isolation
        logger.exception("Parallel fingerprint failed for %s", path)
        return (path, "fingerprinting failed (see server logs)", None, 0.0)


def _index_parallel(files: list[Path], repo: FingerprintStore,
                    workers: int) -> list[IndexedFile]:
    """Fingerprint files in parallel; write results serially to the store.

    Each worker computes the full fingerprint result (spectrogram → peaks →
    hashes) without touching the database. The parent process then inserts
    tracks and hashes one at a time — bulk DB writes stay ordered and safe
    for SQLite while the expensive DSP scales across cores.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    results: list[IndexedFile] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_fingerprint_for_index, p): p for p in files}
        for future in as_completed(futures):
            path, payload, tuples, duration = future.result()
            # Type narrowing for mypy: tuples is (hash, offset, song_id|None).
            if tuples is None:
                results.append(IndexedFile(path=path, track_id=-1, n_hashes=0,
                                           deduplicated=False, ok=False, error=payload))
                continue

            # Parent-side dedup + insert (mirrors index_file's logic).
            existing = repo.find_track_by_file_hash(payload)
            if existing is not None:
                results.append(IndexedFile(
                    path=path, track_id=existing.id,
                    n_hashes=repo.count_hashes_for_track(existing.id),
                    deduplicated=True))
                continue

            from ..fingerprint.hashing import Hash

            track_id = repo.add_track(
                title=path.stem, source_path=str(path), file_hash=payload,
                duration_seconds=duration,
            )
            hashes = [Hash(value=v, anchor_frame=o, song_id=track_id) for v, o, _sid in tuples]
            n_hashes = repo.add_hashes(track_id, hashes)
            results.append(IndexedFile(path=path, track_id=track_id,
                                       n_hashes=n_hashes, deduplicated=False))
            logger.info("Indexed %s: %d hashes (track %d)", path.name, n_hashes, track_id)

    return results


def index_samples(samples: ndarray, sample_rate: int, title: str,
                  repo: FingerprintStore | None = None) -> IndexResult:
    """Index in-memory samples (used by tests and the demo "learn" mode)."""
    from ..fingerprint.fingerprinter import fingerprint_samples

    repo = repo or FingerprintRepository()
    result = fingerprint_samples(samples, sample_rate)
    track_id = repo.add_track(title=title, duration_seconds=result.duration_seconds)
    n = repo.add_hashes(track_id, result.hashes)
    return IndexResult(track_id=track_id, n_hashes=n, deduplicated=False)


__all__ = ["IndexedFile", "compute_file_hash", "index_directory", "index_file", "index_samples"]


def _iter_supported(directory: Path) -> Iterable[Path]:
    """Helper kept for future API: yields supported audio paths."""
    return (p for p in directory.iterdir() if p.suffix.lower() in {
        ".wav", ".flac", ".aiff", ".mp3", ".ogg", ".m4a",
    })
