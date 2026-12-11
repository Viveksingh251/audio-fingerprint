"""Pydantic request/response models for the API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class TrackOut(BaseModel):
    """Public representation of an indexed track."""

    id: int
    title: str
    artist: str | None = None
    album: str | None = None
    duration_seconds: float | None = None
    source_path: str | None = None
    created_at: datetime | None = None


class TrackListOut(BaseModel):
    tracks: list[TrackOut]
    count: int


class MatchOut(BaseModel):
    """A single ranked recognition candidate."""

    track_id: int
    title: str
    artist: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    aligned_hashes: int
    offset_seconds: float


class RecognitionOut(BaseModel):
    """Response body for ``POST /recognize``."""

    is_match: bool
    query_hashes: int
    matched_hashes: int
    duration_seconds: float
    matches: list[MatchOut]


class SongDetailOut(TrackOut):
    """Extended representation returned by ``GET /songs/{id}``."""

    n_hashes: int | None = None
    file_hash: str | None = None


class IndexJobAcceptedOut(BaseModel):
    """Response body for ``POST /index/song?async_mode=true``."""

    job_id: str
    status: Literal["queued"] = "queued"
    message: str = "Indexing started; poll GET /songs/{id} to confirm completion."


class IndexResultOut(BaseModel):
    """Per-file result from ``POST /index``."""

    file: str
    track_id: int
    n_hashes: int
    deduplicated: bool
    ok: bool
    error: str | None = None


class IndexOut(BaseModel):
    results: list[IndexResultOut]
    indexed: int
    failed: int


class ExplainMatchOut(BaseModel):
    """One ranked candidate, including the winning Δt histogram stats."""

    track_id: int
    title: str
    artist: str | None = None
    confidence: float
    aligned_hashes: int
    offset_seconds: float
    # Debug extras (filled for top candidates): per-candidate Δt histogram
    histogram: list[ExplainHistogramBinOut] = Field(default_factory=list)
    total_hits: int = 0                      # every DB hit for this track
    spread: int = 0                          # uniq Δt bins hit (alignment coherence proxy)


class ExplainDensityBin(BaseModel):
    """Peaks per analysis frame (peak-density series)."""

    frame: int
    count: int


class ExplainHashPairOut(BaseModel):
    """An example anchor→target peak pair and its packed hash."""

    anchor_time: int
    anchor_bin: int
    target_time: int
    target_bin: int
    delta_frames: int
    hash: int


class ExplainHistogramBinOut(BaseModel):
    """One bin of a Δt (time-coherence) histogram."""

    delta_frames: int
    votes: int


class RescoreParams(BaseModel):
    """Live re-score parameters for the Insights panel."""

    tolerance: int = Field(default=2, ge=0, le=50)
    min_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    min_aligned_hashes: int = Field(default=1, ge=1, le=10_000)
    top_k: int = Field(default=5, ge=1, le=25)


class ExplainStepTiming(BaseModel):
    """Wall-clock milliseconds for one pipeline stage."""

    step: str
    ms: float


class ExplainResponse(BaseModel):
    """Full payload for the interactive educational walkthrough."""

    duration_seconds: float
    sample_rate: int
    n_fft: int
    hop_length: int
    window: str
    fan_value: int
    # Step 1: waveform (mono, downsampled, values in [-1, 1])
    waveform: list[float]
    # Step 2: spectrogram as column frames [t][bin], 0..1 normalized dB
    spectrogram: list[list[float]]
    spectrogram_frames: int
    spectrogram_bins: int
    # Step 3: constellation peaks (frame, bin, strength 0..1)
    peaks: list[list[float]]
    peak_count: int
    # Step 4: example hash pairs
    hash_examples: list[ExplainHashPairOut]
    hash_count: int
    # Step 5: database lookup
    query_hashes: int
    matched_hashes: int
    db_hits: list[ExplainHashPairOut]
    tracks_searched: int
    # Step 6: time-coherent Δt histogram for the top candidate
    histogram: list[ExplainHistogramBinOut]
    best_delta_frames: int | None = None
    candidate_tracks: int
    # Step 7: final result
    matches: list[ExplainMatchOut]
    timings: list[ExplainStepTiming]
    # ── Insights / Debug extras ─────────────────────────────────
    # Query-side peak density: peaks per frame
    peak_density: list[ExplainDensityBin] = Field(default_factory=list)
    avg_peak_density: float = 0.0
    # Matched-song spectrogram section aligned at the winning offset,
    # columns [t][bin] normalized 0..1 (None when unmatched).
    matched_spectrogram: list[list[float]] | None = None
    matched_spec_offset_seconds: float | None = None
    matched_track_title: str | None = None
    matched_spec_frames: int = 0
    # Parameters the analysis ran with (echoed so the UI can show deltas)
    params: dict[str, float | int | None] = Field(default_factory=dict)


class DetailedRecognitionOut(RecognitionOut):
    """Recognition plus matcher stage timings (detailed=true mode)."""

    timings: dict[str, float] = Field(default_factory=dict)


class HealthOut(BaseModel):
    """Response body for ``GET /health``."""

    status: str                      # "ok" | "degraded"
    app_env: str
    version: str
    database: str                    # backend driver name, e.g. "sqlite"
    database_ok: bool                # DB reachable & tables present
    tracks: int
    cache_enabled: bool
    cache_ok: bool | None            # None when the cache is disabled
    config: dict[str, float | int | str]  # key DSP settings for observability

# ── Batch & async-job schemas ────────────────────────────────────────────


class BatchItemOut(BaseModel):
    """Per-file result inside a batch operation."""

    file: str
    track_id: int | None = None
    n_hashes: int = 0
    ok: bool
    error: str | None = None
    # recognition extras (batch recognize only)
    confidence: float | None = None
    offset_seconds: float | None = None
    matched_hashes: int | None = None
    query_hashes: int | None = None


class BatchOut(BaseModel):
    """Synchronous batch response (small batches processed inline)."""

    results: list[BatchItemOut]
    indexed: int = 0
    failed: int = 0
    matched: int = 0


class JobAcceptedOut(BaseModel):
    """Enqueued background job; poll ``GET /jobs/{job_id}`` for progress."""

    job_id: str
    status: Literal["queued"] = "queued"
    message: str = "Batch accepted; poll GET /jobs/{job_id} for progress."


class JobStatusOut(BaseModel):
    """Progress snapshot for a background batch job."""

    job_id: str
    kind: str                       # "index" | "recognize"
    state: Literal["queued", "running", "done", "failed"]
    total: int
    processed: int
    ok: int
    failed: int
    results: list[BatchItemOut] = Field(default_factory=list)
    error: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


class SlideWindowOut(BaseModel):
    """Sliding-window recognition over a long recording.

    The recording is fingerprinted once; overlapping windows of
    ``window_seconds`` (advance ``step_seconds``) are re-scored so multi-song
    mixes yield one match per segment.
    """

    duration_seconds: float
    window_seconds: float
    step_seconds: float
    segments: list[SlideSegmentOut]


class SlideSegmentOut(BaseModel):
    """One analyzed window of a long recording."""

    start_seconds: float
    is_match: bool
    matches: list[MatchOut]
