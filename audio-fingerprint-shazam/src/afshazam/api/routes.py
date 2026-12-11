"""API route handlers.

Endpoints:
  * ``GET    /health``           — liveness/readiness with DB + cache checks
  * ``GET    /tracks``           — list indexed tracks (alias: ``GET /songs``)
  * ``GET    /songs/{id}``       — track details
  * ``DELETE /tracks/{id}``      — remove a track and its fingerprints
  * ``POST   /index``            — index one or more uploaded audio files
  * ``POST   /index/song``       — index a single uploaded song, or a file already
                                 present on the server (optional background mode)
  * ``POST   /recognize``        — fingerprint an uploaded snippet and match it
"""

from __future__ import annotations

import io
import tempfile
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, JSONResponse, Response

from .. import __version__
from ..audio.loader import AudioLoadError
from ..config import get_settings
from ..database.cache import HashCache
from ..database.repository import FingerprintRepository, FingerprintStore
from ..fingerprint.fingerprinter import EmptyFingerprintError
from ..logging_setup import get_logger
from ..matching.matcher import Matcher
from ..pipelines.explain_pipeline import explain_bytes, rescore_bytes
from ..pipelines.index_pipeline import index_file
from ..pipelines.recognize_pipeline import recognize_bytes
from .dependencies import get_matcher, get_repository
from .jobs import REGISTRY
from .schemas import (
    BatchItemOut,
    BatchOut,
    DetailedRecognitionOut,
    ExplainResponse,
    HealthOut,
    IndexJobAcceptedOut,
    IndexOut,
    IndexResultOut,
    JobAcceptedOut,
    JobStatusOut,
    MatchOut,
    RecognitionOut,
    SlideSegmentOut,
    SlideWindowOut,
    SongDetailOut,
    TrackListOut,
    TrackOut,
)
from .webhooks import fire_webhook

logger = get_logger(__name__)
router = APIRouter()

AUDIO_SUFFIXES = {".wav", ".flac", ".aiff", ".mp3", ".ogg", ".m4a"}


def _fire_index_webhook(results: list[BatchItemOut], indexed: int, failed: int, source: str) -> None:
    """Notify subscribers that a batch indexing operation finished."""
    fire_webhook(
        "index.completed",
        {
            "source": source,
            "indexed": indexed,
            "failed": failed,
            "files": [r.model_dump() for r in results],
            "finished_at": time.time(),
        },
    )


def _save_upload(upload: UploadFile, tmp_dir: str) -> Path:
    """Persist an upload into ``tmp_dir``, enforcing suffix + size limits."""
    settings = get_settings()
    max_bytes = settings.api_max_upload_mb * 1024 * 1024
    filename = upload.filename or "audio.wav"
    suffix = Path(filename).suffix.lower()
    if suffix not in AUDIO_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported audio format {suffix!r}; "
                   f"expected one of {sorted(AUDIO_SUFFIXES)}",
        )
    payload = upload.file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(payload) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds max upload size of {settings.api_max_upload_mb} MB",
        )
    target = Path(tmp_dir) / Path(filename).name
    target.write_bytes(payload)
    return target


def _track_out(track) -> TrackOut:
    return TrackOut(
        id=track.id, title=track.title, artist=track.artist, album=track.album,
        duration_seconds=track.duration_seconds, source_path=track.source_path,
        created_at=track.created_at,
    )


@router.get("/health", response_model=HealthOut, tags=["system"])
def health(repo: FingerprintRepository = Depends(get_repository)) -> HealthOut:
    """Readiness probe: verifies the database is reachable and reports config."""
    settings = get_settings()

    # Database check: a trivial query both verifies connectivity and that
    # the schema exists. Failure degrades to "degraded", never a 500.
    database_ok = True
    tracks = 0
    try:
        tracks = repo.count_tracks()
    except Exception as exc:
        logger.error("healthcheck database failure", extra={"error": str(exc)})
        database_ok = False

    cache = HashCache()
    cache_ok: bool | None = None
    if cache.enabled:
        try:
            cache_ok = cache.get("healthcheck:probe") is None  # read succeeds
        except Exception as exc:
            logger.warning("healthcheck cache failure", extra={"error": str(exc)})
            cache_ok = False

    return HealthOut(
        status="ok" if database_ok else "degraded",
        app_env=settings.app_env,
        version=__version__,
        database=settings.effective_database_url.split("://")[0],
        database_ok=database_ok,
        tracks=tracks,
        cache_enabled=cache.enabled,
        cache_ok=cache_ok,
        config={
            "sample_rate": settings.sample_rate,
            "n_fft": settings.n_fft,
            "win_length": settings.win_length,
            "hop_length": settings.hop_length,
            "window": settings.window,
            "fan_value": settings.fan_value,
            "match_min_confidence": settings.match_min_confidence,
        },
    )


@router.get("/tracks", response_model=TrackListOut, tags=["tracks"])
def list_tracks(
    limit: int = 100, offset: int = 0,
    repo: FingerprintRepository = Depends(get_repository),
) -> TrackListOut:
    """List indexed tracks."""
    tracks = [_track_out(t) for t in repo.list_tracks(limit=limit, offset=offset)]
    return TrackListOut(tracks=tracks, count=repo.count_tracks())


@router.get("/songs", response_model=TrackListOut, tags=["songs"])
def list_songs(
    limit: int = 100, offset: int = 0,
    repo: FingerprintRepository = Depends(get_repository),
) -> TrackListOut:
    """List indexed songs (alias of ``GET /tracks``)."""
    return list_tracks(limit=limit, offset=offset, repo=repo)


@router.get("/songs/{song_id}", response_model=SongDetailOut, tags=["songs"])
def get_song(
    song_id: int, repo: FingerprintRepository = Depends(get_repository),
) -> SongDetailOut:
    """Details of one indexed song, including hash count and content hash."""
    track = repo.get_track(song_id)
    if track is None:
        raise HTTPException(status_code=404, detail=f"Song {song_id} not found")
    detail = _track_out(track).model_dump()
    detail["n_hashes"] = repo.count_hashes_for_track(song_id)
    detail["file_hash"] = getattr(track, "file_hash", None)
    return SongDetailOut(**detail)


@router.delete("/tracks/{track_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["tracks"])
def delete_track(
    track_id: int, repo: FingerprintRepository = Depends(get_repository),
) -> None:
    """Delete a track and cascade its fingerprints."""
    if not repo.delete_track(track_id):
        raise HTTPException(status_code=404, detail=f"Track {track_id} not found")


@router.post("/index", response_model=IndexOut, tags=["index"])
def index_tracks(
    files: list[UploadFile] = File(..., description="Audio files to index"),
    repo: FingerprintRepository = Depends(get_repository),
) -> IndexOut:
    """Index uploaded audio files (offline ingestion via HTTP).

    Files are written to a temp dir because the fingerprinter needs a
    path; results are per-file so partial failures are reported, not fatal.

    TODO: background-task variant (``?async=true``) returning a job id,
    plus a ``POST /index/folder`` for server-side directories.
    """
    settings = get_settings()
    max_bytes = settings.api_max_upload_mb * 1024 * 1024
    results: list[IndexResultOut] = []

    with tempfile.TemporaryDirectory() as tmp:
        for upload in files:
            suffix = Path(upload.filename or "audio.wav").suffix.lower()
            if suffix not in AUDIO_SUFFIXES:
                results.append(IndexResultOut(file=upload.filename or "?", track_id=-1,
                                              n_hashes=0, deduplicated=False,
                                              ok=False, error=f"Unsupported format {suffix!r}"))
                continue
            target = Path(tmp) / (upload.filename or "audio" + suffix)
            payload = upload.file.read()
            if len(payload) > max_bytes:
                results.append(IndexResultOut(file=upload.filename or "?", track_id=-1,
                                              n_hashes=0, deduplicated=False,
                                              ok=False, error="File exceeds max upload size"))
                continue
            target.write_bytes(payload)
            try:
                outcome = index_file(target, repo)
                results.append(IndexResultOut(
                    file=upload.filename or "?", track_id=outcome.track_id,
                    n_hashes=outcome.n_hashes, deduplicated=outcome.deduplicated,
                    ok=outcome.ok, error=outcome.error,
                ))
                logger.info("indexed via API", extra={
                    "file": upload.filename, "track_id": outcome.track_id,
                    "hashes": outcome.n_hashes,
                })
            except Exception as exc:
                logger.exception("Index failed for %s", upload.filename)
                results.append(IndexResultOut(file=upload.filename or "?", track_id=-1,
                                              n_hashes=0, deduplicated=False,
                                              ok=False, error=str(exc)))

    indexed = sum(1 for r in results if r.ok and not r.deduplicated)
    failed = sum(1 for r in results if not r.ok)
    return IndexOut(results=results, indexed=indexed, failed=failed)


# ── Batch indexing: folder / zip / background jobs ─────────────────────


def _index_one_file(path: Path, repo: FingerprintRepository) -> BatchItemOut:
    """Index a single on-disk file, returning a batch item."""
    try:
        outcome = index_file(path, repo)
        return BatchItemOut(
            file=path.name, track_id=outcome.track_id,
            n_hashes=outcome.n_hashes, ok=outcome.ok, error=outcome.error,
        )
    except EmptyFingerprintError as exc:
        return BatchItemOut(file=path.name, ok=False, error=str(exc))
    except AudioLoadError as exc:
        return BatchItemOut(file=path.name, ok=False, error=f"undecodable: {exc}")
    except Exception as exc:
        logger.exception("batch index failed for %s", path.name)
        return BatchItemOut(file=path.name, ok=False, error=str(exc))


def _collect_audio_paths(root: Path) -> list[Path]:
    """Recursively list audio files under ``root`` (sorted for determinism)."""
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES
    )


def _run_batch_index(job_id: str, paths: list[Path], repo: FingerprintRepository) -> None:
    """Background worker: index ``paths`` concurrently, updating the job registry."""
    job = REGISTRY.get(job_id)
    if job is None:
        return
    job.mark_running(len(paths))
    settings = get_settings()
    workers = min(settings.batch_workers, len(paths)) or 1
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for item in pool.map(lambda p: _index_one_file(p, repo), paths):
                job.record(item)
        job.mark_done()
    except Exception as exc:
        logger.exception("batch job %s crashed", job_id)
        job.mark_failed(str(exc))
    snapshot = job.snapshot(job_id)
    _fire_index_webhook(snapshot.results, snapshot.ok, snapshot.failed, f"job:{job_id}")


@router.post("/index/folder", response_model=JobAcceptedOut,
             status_code=status.HTTP_202_ACCEPTED, tags=["index"])
def index_folder(
    background: BackgroundTasks,
    path: str = Form(..., description="Server-side folder containing audio files"),
    repo: FingerprintRepository = Depends(get_repository),
) -> JobAcceptedOut:
    """Batch-index every audio file under a server-side folder (recursive).

    Runs as a background job; poll ``GET /jobs/{job_id}`` for progress and a
    per-file result list. Fires the ``index.completed`` webhook when done.
    """
    root = Path(path)
    if not root.is_dir():
        raise HTTPException(status_code=404, detail=f"Folder not found: {path}")
    paths = _collect_audio_paths(root)
    if not paths:
        raise HTTPException(status_code=422, detail=f"No audio files under {path}")
    job_id = REGISTRY.create("index")
    background.add_task(_run_batch_index, job_id, paths, repo)
    logger.info("folder batch accepted", extra={"folder": path, "files": len(paths), "job": job_id})
    return JobAcceptedOut(job_id=job_id)


@router.post("/index/zip", response_model=JobAcceptedOut,
             status_code=status.HTTP_202_ACCEPTED, tags=["index"])
def index_zip(
    background: BackgroundTasks,
    file: UploadFile = File(..., description="Zip archive of audio files"),
    repo: FingerprintRepository = Depends(get_repository),
) -> JobAcceptedOut:
    """Batch-index every audio file inside an uploaded zip archive.

    The archive is extracted to a temp dir (zip-slip guarded), then processed
    as a background job with progress polling and a completion webhook.
    """
    settings = get_settings()
    payload = file.file.read()
    if len(payload) > settings.api_max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Zip exceeds max upload size")
    if not zipfile.is_zipfile(io.BytesIO(payload)):
        raise HTTPException(status_code=415, detail="Upload is not a zip archive")

    extract_dir = Path(tempfile.mkdtemp(prefix="afs-zip-"))
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            for member in zf.namelist():
                # zip-slip guard: refuse absolute paths and ../ traversal
                target = (extract_dir / member).resolve()
                if not target.is_relative_to(extract_dir.resolve()):
                    raise HTTPException(status_code=422,
                                        detail=f"Unsafe zip member: {member}")
            zf.extractall(extract_dir)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Corrupt zip archive: {exc}") from exc

    paths = _collect_audio_paths(extract_dir)
    if not paths:
        raise HTTPException(status_code=422, detail="Zip contains no audio files")
    job_id = REGISTRY.create("index")

    def _run_and_cleanup() -> None:
        try:
            _run_batch_index(job_id, paths, repo)
        finally:
            import shutil
            shutil.rmtree(extract_dir, ignore_errors=True)

    background.add_task(_run_and_cleanup)
    logger.info("zip batch accepted", extra={"files": len(paths), "job": job_id})
    return JobAcceptedOut(job_id=job_id)


@router.get("/jobs/{job_id}", response_model=JobStatusOut, tags=["index"])
def job_status(job_id: str) -> JobStatusOut:
    """Progress snapshot for a background batch job."""
    snapshot = REGISTRY.status(job_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return snapshot


@router.post("/recognize/batch", response_model=BatchOut, tags=["recognize"])
def recognize_batch(
    files: list[UploadFile] = File(..., description="Audio snippets to recognize"),
    matcher: Matcher = Depends(get_matcher),
) -> BatchOut:
    """Recognize several query snippets in one call (processed concurrently).

    Individual failures do not abort the batch; per-file outcomes are
    returned. Fires the ``recognition.completed`` webhook per file.
    """
    settings = get_settings()
    max_bytes = settings.api_max_upload_mb * 1024 * 1024
    payloads: list[tuple[str, bytes]] = []
    for upload in files:
        data = upload.file.read()
        if len(data) > max_bytes:
            payloads.append((upload.filename or "?", b""))
            continue
        payloads.append((upload.filename or "?", data))

    def _recognize_one(name: str, data: bytes) -> BatchItemOut:
        if not data:
            return BatchItemOut(file=name, ok=False, error="File exceeds max upload size")
        t0 = time.perf_counter()
        try:
            output = recognize_bytes(data, matcher)
            best = output.matches[0] if output.matches else None
            fire_webhook("recognition.completed", {
                "file": name,
                "is_match": output.is_match,
                "title": best.title if best else None,
                "confidence": best.confidence if best else None,
                "query_hashes": output.query_hashes,
                "matched_hashes": output.matched_hashes,
                "duration_seconds": round(time.perf_counter() - t0, 3),
            })
            return BatchItemOut(
                file=name, ok=True,
                confidence=best.confidence if best else None,
                offset_seconds=best.offset_seconds if best else None,
                matched_hashes=output.matched_hashes,
                query_hashes=output.query_hashes,
            )
        except (AudioLoadError, EmptyFingerprintError) as exc:
            return BatchItemOut(file=name, ok=False, error=str(exc))
        except Exception as exc:
            logger.exception("batch recognize failed for %s", name)
            return BatchItemOut(file=name, ok=False, error=str(exc))

    workers = min(settings.batch_workers, len(payloads)) or 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda p: _recognize_one(*p), payloads))
    matched = sum(1 for r in results if r.confidence is not None)
    return BatchOut(results=results, matched=matched,
                    failed=sum(1 for r in results if not r.ok))


# ── Sliding-window recognition for long recordings ────────────────────


@router.post("/recognize/sliding", response_model=SlideWindowOut, tags=["recognize"])
def recognize_sliding(
    file: UploadFile = File(..., description="Long recording (mixtape, DJ set, radio capture)"),
    window_seconds: float = Form(12.0, gt=1, le=60),
    step_seconds: float = Form(6.0, gt=0.5, le=30),
    matcher: Matcher = Depends(get_matcher),
) -> SlideWindowOut:
    """Sliding-window recognition over a long recording.

    Fingerprints the full recording once, then scores overlapping windows
    (advance ``step_seconds``) independently — a mixtape yields one match per
    segment. Only segments with any DB hit are reported.
    """
    settings = get_settings()
    payload = file.file.read()
    if len(payload) > settings.api_max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds max upload size")
    from ..audio.loader import load_audio_bytes
    from ..fingerprint.fingerprinter import fingerprint_samples

    audio = load_audio_bytes(payload, settings.sample_rate)
    fp = fingerprint_samples(audio.samples, settings.sample_rate)
    frames_per_second = settings.sample_rate / settings.hop_length
    win_frames = max(1, int(window_seconds * frames_per_second))
    step_frames = max(1, int(step_seconds * frames_per_second))

    segments: list[SlideSegmentOut] = []
    total_frames = fp.spectrogram.shape[1]
    start = 0
    while start + 2 <= total_frames:
        end = min(start + win_frames, total_frames)
        window_hashes = [
            h for h in fp.hashes if start <= h.anchor_frame < end
        ]
        if window_hashes:
            out = matcher.match(
                window_hashes,
                (end - start) * settings.hop_length / settings.sample_rate,
            )
            if out.matches:
                segments.append(SlideSegmentOut(
                    start_seconds=round(start / frames_per_second, 2),
                    is_match=out.is_match,
                    matches=[
                        MatchOut(
                            track_id=m.track_id, title=m.title, artist=m.artist,
                            confidence=m.confidence, aligned_hashes=m.aligned_hashes,
                            offset_seconds=m.offset_seconds,
                        )
                        for m in out.matches
                    ],
                ))
        start += step_frames
    fire_webhook("recognition.sliding", {
        "duration_seconds": fp.duration_seconds,
        "window_seconds": window_seconds,
        "segments": len(segments),
    })
    return SlideWindowOut(
        duration_seconds=round(fp.duration_seconds, 3),
        window_seconds=window_seconds,
        step_seconds=step_seconds,
        segments=segments,
    )


# ── Constellation / spectrogram export ────────────────────────────────


@router.get("/tracks/{track_id}/constellation", tags=["tracks"])
def track_constellation(
    track_id: int,
    format: str = Query("json", pattern="^(json|png)$"),
    repo: FingerprintRepository = Depends(get_repository),
) -> Response:
    """Constellation map of an indexed track as JSON points or a PNG image.

    JSON: ``{"peaks": [[frame, bin, strength], ...], "frames": n, "bins": m}``
    PNG: heatmap with glowing peak overlay (matching the frontend style).
    """
    track = repo.get_track(track_id)
    source = getattr(track, "source_path", None) if track else None
    if not source or not Path(source).is_file():
        raise HTTPException(status_code=404, detail="Track source file unavailable")
    settings = get_settings()
    from ..audio.loader import load_audio
    from ..fingerprint.fingerprinter import fingerprint_samples

    audio = load_audio(Path(source), settings.sample_rate)
    fp = fingerprint_samples(audio.samples, settings.sample_rate)
    s_db = fp.spectrogram
    amps = [p.value_db for p in fp.peaks]
    lo = min(amps) if amps else 0.0
    rng = (max(amps) - lo) or 1.0

    if format == "json":
        return JSONResponse(content={
            "track_id": track_id,
            "title": track.title if track else None,
            "frames": int(s_db.shape[1]),
            "bins": int(s_db.shape[0]),
            "hop_seconds": settings.hop_length / settings.sample_rate,
            "peaks": [
                [p.frame, p.freq_bin, round((p.value_db - lo) / rng, 4)]
                for p in fp.peaks
            ],
        })

    # PNG rendering (no external imaging deps — direct BMP-free pixel buffer)
    import struct
    import zlib

    frames, bins = s_db.shape[1], s_db.shape[0]
    W, H = min(frames, 1200), min(bins, 400)
    col_step = max(1, frames // W)
    row_step = max(1, bins // H)
    s_min, s_max = float(s_db.min()), float(s_db.max())
    s_rng = (s_max - s_min) or 1.0
    stops = [(2, 6, 23), (30, 27, 75), (76, 29, 149), (124, 58, 237),
             (219, 39, 119), (251, 146, 60), (253, 224, 71)]

    def _heat(v: float) -> tuple[int, int, int]:
        s = min(0.999, max(0.0, v)) * (len(stops) - 1)
        i = int(s)
        t = s - i
        a, b = stops[i], stops[i + 1]
        return (int(a[0] + (b[0] - a[0]) * t),
                int(a[1] + (b[1] - a[1]) * t),
                int(a[2] + (b[2] - a[2]) * t))

    # pixel grid: downsample by max-pooling
    pooled = s_db[: bins // row_step * row_step, : frames // col_step * col_step]
    pooled = pooled.reshape(bins // row_step, row_step, frames // col_step, col_step).max(axis=(1, 3))
    ph, pw = pooled.shape
    norm = (pooled - s_min) / s_rng

    rows: list[bytearray] = []
    for y in range(ph):
        row = bytearray([0])  # PNG filter byte
        for x in range(pw):
            r, g, b = _heat(float(norm[y, x]))
            row += bytes((r, g, b))
        rows.append(row)

    # draw peaks as bright cyan dots
    for p in fp.peaks:
        px = min(pw - 1, p.frame // col_step)
        py = min(ph - 1, p.freq_bin // row_step)
        row_b = rows[py]
        row_b[1 + px * 3] = 165
        row_b[2 + px * 3] = 243
        row_b[3 + px * 3] = 252

    raw = bytes(b"".join(rows))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", pw, ph, 8, 2, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr)
           + _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b""))
    return Response(content=png, media_type="image/png")


@router.post(
    "/index/song",
    response_model=IndexOut | IndexJobAcceptedOut,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["index"],
)
def index_song(
    background: BackgroundTasks,
    file: UploadFile | None = File(None, description="Audio file to index"),
    path: str | None = Form(None, description="Server-side path of an audio file to index"),
    async_mode: bool = Form(False, description="Index in a background task and return a job id"),
    repo: FingerprintStore = Depends(get_repository),
) -> IndexOut | IndexJobAcceptedOut:
    """Index a single song — either an upload or an existing server-side file.

    With ``async_mode=true`` the work runs in a background task and the
    response is ``202`` with a ``job_id``; poll ``GET /songs/{id}`` to confirm.
    """
    if (file is None) == (path is None):
        raise HTTPException(
            status_code=400,
            detail="Provide exactly one of: a 'file' upload or a 'path' field",
        )
    if path is not None:
        target = Path(path)
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"File not found: {path}")
        if target.suffix.lower() not in AUDIO_SUFFIXES:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported audio format {target.suffix!r}",
            )
        source_name = target.name

        def _run() -> None:
            index_file(target, repo)

        if async_mode:
            background.add_task(_run)
            return IndexJobAcceptedOut(job_id=uuid.uuid4().hex)
        try:
            outcome = index_file(target, repo)
        except AudioLoadError as exc:
            logger.warning("index rejected: undecodable audio (%s)", path)
            raise HTTPException(status_code=422, detail={
                "error": "undecodable_audio", "message": str(exc),
            }) from exc
        except EmptyFingerprintError as exc:
            logger.warning("index rejected: unusable audio (%s)", path)
            raise HTTPException(status_code=422, detail={
                "error": "unusable_audio", "message": str(exc),
                "hint": "Songs must be at least 0.25 s and non-silent.",
            }) from exc
        except Exception as exc:
            logger.exception("Index failed for %s", path)
            raise HTTPException(status_code=500, detail="Internal indexing error") from exc
        return IndexOut(results=[IndexResultOut(
            file=source_name, track_id=outcome.track_id, n_hashes=outcome.n_hashes,
            deduplicated=outcome.deduplicated, ok=outcome.ok, error=outcome.error,
        )], indexed=1 if outcome.ok and not outcome.deduplicated else 0,
            failed=0 if outcome.ok else 1)

    # Upload path — the fingerprinter needs a real path, so spill to a temp dir.
    assert file is not None
    filename = file.filename or "audio.wav"
    with tempfile.TemporaryDirectory() as tmp:
        target = _save_upload(file, tmp)

        def _run() -> None:
            index_file(target, repo)

        if async_mode:
            # The temp dir is deleted when this block exits, so copy the file
            # to a location that survives until the background task runs.
            persistent_dir = tempfile.mkdtemp(prefix="afs-index-")
            persistent = Path(persistent_dir) / target.name
            persistent.write_bytes(target.read_bytes())

            def _run_upload() -> None:
                try:
                    index_file(persistent, repo)
                finally:
                    persistent.unlink(missing_ok=True)
                    Path(persistent_dir).rmdir()

            background.add_task(_run_upload)
            return IndexJobAcceptedOut(job_id=uuid.uuid4().hex)
        try:
            outcome = index_file(target, repo)
        except AudioLoadError as exc:
            logger.warning("index rejected: undecodable audio (%s)", filename)
            raise HTTPException(status_code=422, detail={
                "error": "undecodable_audio", "message": str(exc),
            }) from exc
        except EmptyFingerprintError as exc:
            logger.warning("index rejected: unusable audio (%s)", filename)
            raise HTTPException(status_code=422, detail={
                "error": "unusable_audio", "message": str(exc),
                "hint": "Songs must be at least 0.25 s and non-silent.",
            }) from exc
        except Exception as exc:
            logger.exception("Index failed for %s", filename)
            raise HTTPException(status_code=500, detail="Internal indexing error") from exc
    return IndexOut(results=[IndexResultOut(
        file=filename, track_id=outcome.track_id, n_hashes=outcome.n_hashes,
        deduplicated=outcome.deduplicated, ok=outcome.ok, error=outcome.error,
    )], indexed=1 if outcome.ok and not outcome.deduplicated else 0,
        failed=0 if outcome.ok else 1)


@router.get("/audio/{track_id}", tags=["tracks"])
def stream_audio(
    track_id: int,
    repo: FingerprintRepository = Depends(get_repository),
) -> FileResponse:
    """Stream the source audio file of an indexed track (for Daily Challenge
    and Blind Test mystery clips). Requires the original file to still exist
    on the server; 404 otherwise. Media type inferred from the suffix."""
    track = repo.get_track(track_id)
    if track is None:
        raise HTTPException(status_code=404, detail=f"Track {track_id} not found")
    source = getattr(track, "source_path", None)
    if not source:
        raise HTTPException(status_code=404, detail="Track has no source file recorded")
    path = Path(source)
    if not path.is_file():
        raise HTTPException(status_code=410, detail="Track source file no longer exists")
    media_types = {
        ".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg",
        ".ogg": "audio/ogg", ".m4a": "audio/mp4", ".aiff": "audio/aiff",
    }
    return FileResponse(
        path,
        media_type=media_types.get(path.suffix.lower(), "application/octet-stream"),
        filename=path.name,
    )


@router.post("/explain", response_model=ExplainResponse, tags=["recognize"])
def explain(
    file: UploadFile = File(..., description="Audio snippet to analyze step by step"),
    tolerance: int = Form(2, ge=0, le=50, description="Δt jitter window (± frames)"),
    min_confidence: float = Form(0.0, ge=0.0, le=1.0),
    min_aligned_hashes: int = Form(1, ge=1, le=10_000),
    top_k: int = Form(5, ge=1, le=25),
    matcher: Matcher = Depends(get_matcher),
) -> ExplainResponse:
    """Educational walkthrough: run the full pipeline and expose every stage.

    Returns the raw waveform, spectrogram, constellation peaks, example
    hash pairs, database-lookup hits, the Δt histogram, and the final
    ranked matches — everything the interactive learning mode renders.
    """
    settings = get_settings()
    payload = file.file.read()
    if len(payload) > settings.api_max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds max upload size")
    try:
        return explain_bytes(
            payload,
            matcher,
            params={
                "tolerance": tolerance,
                "min_confidence": min_confidence,
                "min_aligned_hashes": min_aligned_hashes,
                "top_k": top_k,
            },
        )
    except AudioLoadError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "undecodable_audio",
                "message": "Could not decode the uploaded audio.",
                "hint": "Send a complete wav/flac/ogg/mp3/m4a file.",
            },
        ) from exc
    except EmptyFingerprintError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "unusable_audio",
                "message": str(exc),
                "hint": "Record at least 0.25 s of audible audio; 5-15 s works best.",
            },
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Explain walkthrough failed")
        raise HTTPException(status_code=500, detail="Internal explanation error") from exc


@router.post("/explain/score", response_model=ExplainResponse, tags=["recognize"])
def explain_score(
    file: UploadFile = File(..., description="Audio snippet to re-score"),
    tolerance: int = Form(2, ge=0, le=50, description="Δt jitter window (± frames)"),
    min_confidence: float = Form(0.0, ge=0.0, le=1.0),
    min_aligned_hashes: int = Form(1, ge=1, le=10_000),
    top_k: int = Form(5, ge=1, le=25),
    matcher: Matcher = Depends(get_matcher),
) -> ExplainResponse:
    """Lightweight live re-score: re-vote the query with new matching knobs.

    Used by the Insights/Debug panel when parameter sliders change — skips the
    waveform/spectrogram transport payloads, returning only matches, per-track
    Δt histograms and lookup stats.
    """
    settings = get_settings()
    payload = file.file.read()
    if len(payload) > settings.api_max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds max upload size")
    try:
        return rescore_bytes(
            payload,
            matcher,
            tolerance=tolerance,
            min_confidence=min_confidence,
            min_aligned_hashes=min_aligned_hashes,
            top_k=top_k,
        )
    except AudioLoadError as exc:
        raise HTTPException(
            status_code=422,
            detail={"error": "undecodable_audio", "message": "Could not decode the uploaded audio."},
        ) from exc
    except EmptyFingerprintError as exc:
        raise HTTPException(
            status_code=422,
            detail={"error": "unusable_audio", "message": str(exc)},
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Explain re-score failed")
        raise HTTPException(status_code=500, detail="Internal re-score error") from exc


# ── One-click demo mode ────────────────────────────────────────────────


@router.post("/demo/load", response_model=BatchOut, tags=["system"])
def load_demo_corpus(
    repo: FingerprintRepository = Depends(get_repository),
) -> BatchOut:
    """One-click demo: synthesize + index 6 copyright-safe demo songs.

    Idempotent — re-calling adds nothing (files are reused and the indexer
    deduplicates by content hash). Designed for presentations: a fresh
    deployment is demo-ready with a single click.
    """
    from ..pipelines.demo_corpus import build_demo_corpus

    settings = get_settings()
    paths = build_demo_corpus(settings.song_library_dir / "demo")
    results: list[BatchItemOut] = []
    for p in paths:
        item = _index_one_file(p, repo)
        results.append(item)
    indexed = sum(1 for r in results if r.ok)
    fire_webhook("demo.loaded", {"indexed": indexed, "files": len(paths)})
    return BatchOut(results=results, indexed=indexed,
                    failed=sum(1 for r in results if not r.ok))


@router.get("/demo/tracks", response_model=TrackListOut, tags=["system"])
def demo_tracks(
    repo: FingerprintRepository = Depends(get_repository),
) -> TrackListOut:
    """List the demo songs currently indexed (title contains 'demo-')."""
    tracks = [t for t in repo.list_tracks(limit=200) if (t.source_path or "").find("demo") != -1]
    return TrackListOut(tracks=[_track_out(t) for t in tracks], count=len(tracks))


@router.post("/recognize", response_model=None, tags=["recognize"])
def recognize(
    file: UploadFile = File(..., description="Audio snippet to identify"),
    detailed: bool = Query(False, description="Include top-K competitor breakdown"),
    top_k: int = Query(3, ge=1, le=10, description="How many candidates to return"),
    matcher: Matcher = Depends(get_matcher),
) -> RecognitionOut | DetailedRecognitionOut:
    """Recognize an uploaded audio snippet against the indexed catalog.

    With ``detailed=true`` returns up to ``top_k`` ranked candidates with
    confidence/offset for each (useful for competitor analysis), otherwise the
    standard top-3. Fires the ``recognition.completed`` webhook.
    """
    settings = get_settings()
    payload = file.file.read()
    if len(payload) > settings.api_max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds max upload size")

    try:
        output = recognize_bytes(payload, matcher, top_k=top_k if detailed else 3)
    except AudioLoadError as exc:
        # Undecodable payload: the bytes are bad, not the server — client error.
        logger.warning("recognition rejected: undecodable audio",
                       extra={"error": str(exc)})
        raise HTTPException(
            status_code=422,
            detail={
                "error": "undecodable_audio",
                "message": "Could not decode the uploaded audio.",
                "hint": "Send a complete wav/flac/ogg/mp3/m4a file; "
                        "the payload may be truncated or not audio at all.",
            },
        ) from exc
    except EmptyFingerprintError as exc:
        # Decodes fine but has nothing to fingerprint (too short / silent).
        logger.info("recognition rejected: %s", exc)
        raise HTTPException(
            status_code=422,
            detail={
                "error": "unusable_audio",
                "message": str(exc),
                "hint": "Record at least 0.25 s of audible (non-silent) audio; "
                        "5-15 s gives the best results.",
            },
        ) from exc
    except Exception as exc:
        logger.exception("Recognition failed")
        raise HTTPException(status_code=500, detail="Internal recognition error") from exc

    fire_webhook("recognition.completed", {
        "file": file.filename,
        "is_match": output.is_match,
        "title": output.best.title if output.best else None,
        "confidence": output.best.confidence if output.best else None,
        "query_hashes": output.query_hashes,
        "matched_hashes": output.matched_hashes,
        "detailed": detailed,
    })
    logger.info("recognition served", extra={
        "query_hashes": output.query_hashes,
        "matched_hashes": output.matched_hashes,
        "is_match": output.is_match,
    })
    if not detailed:
        return RecognitionOut(
            is_match=output.is_match,
            query_hashes=output.query_hashes,
            matched_hashes=output.matched_hashes,
            duration_seconds=output.duration_seconds,
            matches=[
                MatchOut(track_id=m.track_id, title=m.title, artist=m.artist,
                         confidence=m.confidence, aligned_hashes=m.aligned_hashes,
                         offset_seconds=m.offset_seconds)
                for m in output.matches
            ],
        )
    # Detailed mode: every candidate plus per-candidate alignment diagnostics.
    return DetailedRecognitionOut(
        is_match=output.is_match,
        query_hashes=output.query_hashes,
        matched_hashes=output.matched_hashes,
        duration_seconds=output.duration_seconds,
        matches=[
            MatchOut(track_id=m.track_id, title=m.title, artist=m.artist,
                     confidence=m.confidence, aligned_hashes=m.aligned_hashes,
                     offset_seconds=m.offset_seconds)
            for m in output.matches
        ],
        timings={
            "lookup_ms": output.timings.lookup_ms,
            "vote_ms": output.timings.vote_ms,
            "total_ms": output.timings.total_ms,
        },
    )
