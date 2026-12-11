"""Educational walkthrough pipeline: audio → every intermediate artifact.

Used by ``POST /explain`` to power the interactive learning mode. Instead of
returning only the final matches (like :func:`recognize_bytes`), this exposes
each internal stage of the Shazam algorithm so the frontend can walk the user
through it step by step:

  1. Raw waveform (mono, normalized)
  2. Spectrogram (STFT → dB → 0..1 normalized, downsampled for transport)
  3. Peak extraction (the constellation map)
  4. Hash generation (example anchor→target pairs and their packed hashes)
  5. Database lookup (which query hashes exist in the catalog)
  6. Time-coherent matching (Δt histogram for the winning track)
  7. Final result (ranked matches)
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from ..api.schemas import (
    ExplainDensityBin,
    ExplainHashPairOut,
    ExplainHistogramBinOut,
    ExplainMatchOut,
    ExplainResponse,
    ExplainStepTiming,
)
from ..audio.loader import load_audio, load_audio_bytes
from ..config import get_settings
from ..database.repository import FingerprintRepository
from ..fingerprint.fingerprinter import fingerprint_samples
from ..matching.matcher import Matcher

# Live re-score knobs the Insights panel can tune per request.
RESCORE_DEFAULTS = {"tolerance": 2, "min_confidence": 0.0, "min_aligned_hashes": 1, "top_k": 5}

logger = logging.getLogger(__name__)

# Transport budget: the spectrogram dominates payload size, so it is
# column-downsampled before serialization.
WAVEFORM_POINTS = 1200
MAX_SPEC_COLUMNS = 400
MAX_SPEC_ROWS = 128
HASH_EXAMPLES = 8
DB_HIT_SAMPLES = 12


def _downsample_waveform(samples: np.ndarray, points: int = WAVEFORM_POINTS) -> list[float]:
    """Min/max envelope of the mono signal, normalized to [-1, 1]."""
    if samples.size == 0:
        return []
    peak = float(np.max(np.abs(samples))) or 1.0
    chunk = max(1, samples.size // points)
    trimmed = samples[: chunk * points]
    blocks = trimmed.reshape(-1, chunk)
    lo = blocks.min(axis=1)
    hi = blocks.max(axis=1)
    envelope: list[float] = []
    for a, b in zip(lo, hi, strict=True):
        envelope.append(round(float(a) / peak, 4))
        if b != a:
            envelope.append(round(float(b) / peak, 4))
    return envelope


def _normalize_spectrogram(s_db: np.ndarray) -> tuple[list[list[float]], int, int]:
    """Downsample + normalize the dB spectrogram to 0..1 columns [t][bin]."""
    bins, frames = s_db.shape
    # Column reduction (time)
    if frames > MAX_SPEC_COLUMNS:
        idx = np.linspace(0, frames - 1, MAX_SPEC_COLUMNS).astype(int)
        s_db = s_db[:, idx]
        frames = MAX_SPEC_COLUMNS
    # Row reduction (frequency): max-pool adjacent bins, log-spaced-ish
    if bins > MAX_SPEC_ROWS:
        pool = int(np.ceil(bins / MAX_SPEC_ROWS))
        pad = (-bins) % pool
        padded = np.pad(s_db, ((0, pad), (0, 0)), constant_values=s_db.min())
        s_db = padded.reshape(-1, pool, s_db.shape[1]).max(axis=1)
        bins = s_db.shape[0]
    lo, hi = float(s_db.min()), float(s_db.max())
    rng = (hi - lo) or 1.0
    normed = ((s_db - lo) / rng).astype(float)
    return normed.T.round(4).tolist(), frames, bins


def _per_track_histograms(
    lookup: dict[int, list[tuple[int, int]]],
    grouped: dict[int, list[int]],
    track_ids: list[int],
) -> dict[int, tuple[list[ExplainHistogramBinOut], int, int, int]]:
    """Per-candidate Δt histograms: ``(bins, total_hits, spread, best_delta)``."""
    out: dict[int, tuple[list[ExplainHistogramBinOut], int, int, int]] = {}
    for tid in track_ids:
        deltas: list[int] = []
        for value, hits in lookup.items():
            for hit_tid, db_off in hits:
                if hit_tid != tid:
                    continue
                for q_off in grouped.get(value, ()):
                    deltas.append(db_off - q_off)
        if not deltas:
            continue
        uniq, counts = np.unique(np.asarray(deltas, dtype=np.int64), return_counts=True)
        out[tid] = (
            [
                ExplainHistogramBinOut(delta_frames=int(d), votes=int(c))
                for d, c in zip(uniq.tolist(), counts.tolist())
            ],
            len(deltas),
            int(uniq.size),
            int(uniq[int(np.argmax(counts))]),
        )
    return out


def _matched_track_spectrogram(
    track_id: int,
    offset_frames: int,
    n_columns: int,
) -> list[list[float]] | None:
    """Spectrogram of the matched song section starting at the winning offset.

    Loads the track's source file (when still available on disk), fingerprints
    the region around the alignment offset and returns columns [t][bin] in
    0..1 normalized dB, or ``None`` when the source is unavailable.
    """
    repo = FingerprintRepository()
    track = repo.get_track(track_id)
    source = getattr(track, "source_path", None) if track else None
    if not source:
        return None
    path = Path(source)
    if not path.is_file():
        return None
    settings = get_settings()
    try:
        audio = load_audio(path, settings.sample_rate)
        hop_frames = settings.hop_length
        # Take a window of audio starting slightly before the aligned offset.
        start = max(0, int(offset_frames * hop_frames) - hop_frames)
        length = int(n_columns * hop_frames * 1.1) + 2 * hop_frames
        section = audio.samples[start : start + length]
        if section.size < settings.n_fft:
            return None
        fp = fingerprint_samples(section, settings.sample_rate)
        spec, _, _ = _normalize_spectrogram(fp.spectrogram)
        return spec
    except (ValueError, IndexError, RuntimeError):
        logger.warning("matched-track spectrogram unavailable for track %s", track_id)
        return None


def _peak_density(peaks: list[tuple[int, int, float]], n_frames: int) -> list[ExplainDensityBin]:
    """Peaks per frame — the constellation's density profile."""
    counts = np.zeros(max(n_frames, 1), dtype=np.int64)
    for frame, _bin, _s in peaks:
        if 0 <= frame < counts.size:
            counts[frame] += 1
    return [ExplainDensityBin(frame=int(i), count=int(c)) for i, c in enumerate(counts)]


def explain_bytes(
    raw: bytes,
    matcher: Matcher | None = None,
    *,
    params: dict[str, float | int] | None = None,
) -> ExplainResponse:
    """Run the full pipeline on an in-memory payload, exposing every stage."""
    settings = get_settings()
    knobs = dict(RESCORE_DEFAULTS)
    if params:
        knobs.update({k: v for k, v in params.items() if k in knobs})
    timings: list[ExplainStepTiming] = []

    def _mark(step: str, t0: float) -> None:
        timings.append(ExplainStepTiming(step=step, ms=round((time.perf_counter() - t0) * 1000, 2)))

    matcher = matcher or Matcher(FingerprintRepository())
    t0 = time.perf_counter()
    audio = load_audio_bytes(raw, settings.sample_rate)
    _mark("load_audio", t0)

    # Steps 1-4: waveform → spectrogram → peaks → hashes
    t0 = time.perf_counter()
    fp = fingerprint_samples(audio.samples, settings.sample_rate)
    _mark("fingerprint", t0)

    waveform = _downsample_waveform(audio.samples)
    spec, n_frames, n_bins = _normalize_spectrogram(fp.spectrogram)

    peak_amp = [p.value_db for p in fp.peaks]
    lo = min(peak_amp) if peak_amp else 0.0
    rng = (max(peak_amp) - lo) or 1.0
    peaks_payload = [
        [p.frame, p.freq_bin, round((p.value_db - lo) / rng, 4)] for p in fp.peaks
    ]

    coords = sorted((p.frame, p.freq_bin) for p in fp.peaks)
    coord_set = set(coords)
    hash_examples: list[ExplainHashPairOut] = []
    seen_anchors: set[int] = set()
    # Prefer showing pairs whose BOTH endpoints are visible constellation peaks
    for h in fp.hashes:
        if len(hash_examples) >= HASH_EXAMPLES:
            break
        if h.anchor_frame in seen_anchors:
            continue
        f1, delta_t, f2 = _unpack(h.value)
        t2 = h.anchor_frame + delta_t
        if (h.anchor_frame, f1) in coord_set and (t2, f2) in coord_set:
            seen_anchors.add(h.anchor_frame)
            hash_examples.append(
                ExplainHashPairOut(
                    anchor_time=h.anchor_frame, anchor_bin=f1,
                    target_time=t2, target_bin=f2,
                    delta_frames=delta_t, hash=h.value,
                ),
            )

    # Step 5: database lookup (replayed so we can show per-hash hits)
    repo = matcher.repo
    hash_values = [h.value for h in fp.hashes]
    t0 = time.perf_counter()
    lookup = repo.lookup_hashes(hash_values) if hash_values else {}
    _mark("db_lookup", t0)
    matched_hashes = sum(len(v) for v in lookup.values())
    db_hit_samples: list[ExplainHashPairOut] = []
    for h in fp.hashes:
        if len(db_hit_samples) >= DB_HIT_SAMPLES:
            break
        hits = lookup.get(h.value)
        if not hits:
            continue
        f1, delta_t, f2 = _unpack(h.value)
        db_hit_samples.append(
            ExplainHashPairOut(
                anchor_time=h.anchor_frame, anchor_bin=f1,
                target_time=h.anchor_frame + delta_t, target_bin=f2,
                delta_frames=delta_t, hash=h.value,
            ),
        )

    # Step 6: Δt histograms per candidate track (time-coherent matching)
    t0 = time.perf_counter()
    match_output = matcher.match(
        fp.hashes,
        fp.duration_seconds,
        tolerance=int(knobs["tolerance"]),
        min_confidence=float(knobs["min_confidence"]),
        min_aligned_hashes=int(knobs["min_aligned_hashes"]),
        top_k=int(knobs["top_k"]),
    )
    histogram: list[ExplainHistogramBinOut] = []
    best_delta: int | None = None
    candidates = 0
    matches = match_output.matches
    hist_map: dict[int, tuple[list[ExplainHistogramBinOut], int, int, int]] = {}
    if matches:
        grouped: dict[int, list[int]] = {}
        for h in fp.hashes:
            grouped.setdefault(h.value, []).append(h.anchor_frame)
        track_ids: set[int] = set()
        for hits in lookup.values():
            for tid, _db_off in hits:
                track_ids.add(tid)
        candidates = len(track_ids)
        hist_map = _per_track_histograms(lookup, grouped, list(track_ids))
        winner = hist_map.get(matches[0].track_id)
        if winner:
            histogram, _total, _spread, best_delta = winner
    _mark("delta_voting", t0)

    return ExplainResponse(
        duration_seconds=round(fp.duration_seconds, 3),
        sample_rate=settings.sample_rate,
        n_fft=settings.n_fft,
        hop_length=settings.hop_length,
        window=settings.window,
        fan_value=settings.fan_value,
        waveform=waveform,
        spectrogram=spec,
        spectrogram_frames=n_frames,
        spectrogram_bins=n_bins,
        peaks=peaks_payload,
        peak_count=len(fp.peaks),
        hash_examples=hash_examples,
        hash_count=len(fp.hashes),
        query_hashes=len(fp.hashes),
        matched_hashes=matched_hashes,
        db_hits=db_hit_samples,
        tracks_searched=repo.count_tracks(),
        histogram=histogram,
        best_delta_frames=best_delta,
        candidate_tracks=candidates,
        matches=[
            ExplainMatchOut(
                track_id=m.track_id, title=m.title, artist=m.artist,
                confidence=m.confidence, aligned_hashes=m.aligned_hashes,
                offset_seconds=m.offset_seconds,
                histogram=hist_map.get(m.track_id, ([], 0, 0, 0))[0],
                total_hits=hist_map.get(m.track_id, ([], 0, 0, 0))[1],
                spread=hist_map.get(m.track_id, ([], 0, 0, 0))[2],
            )
            for m in match_output.matches
        ],
        timings=timings,
        peak_density=_peak_density(
            [(int(p[0]), int(p[1]), float(p[2])) for p in peaks_payload], n_frames,
        ),
        avg_peak_density=(
            round(len(fp.peaks) / max(1, n_frames), 3)
        ),
        matched_spectrogram=(
            _matched_track_spectrogram(
                matches[0].track_id,
                round(matches[0].offset_seconds * settings.sample_rate / settings.hop_length),
                n_frames,
            )
            if matches else None
        ),
        matched_spec_offset_seconds=(matches[0].offset_seconds if matches else None),
        matched_track_title=(matches[0].title if matches else None),
        matched_spec_frames=(n_frames if matches else 0),
        params={
            "tolerance": int(knobs["tolerance"]),
            "min_confidence": float(knobs["min_confidence"]),
            "min_aligned_hashes": int(knobs["min_aligned_hashes"]),
            "top_k": int(knobs["top_k"]),
        },
    )


def rescore_bytes(
    raw: bytes,
    matcher: Matcher | None = None,
    *,
    tolerance: int = 2,
    min_confidence: float = 0.0,
    min_aligned_hashes: int = 1,
    top_k: int = 5,
) -> ExplainResponse:
    """Lightweight live re-score: fingerprint once, re-vote with new knobs.

    Skips the expensive spectrogram/waveform/payload work of the full
    walkthrough — used by the Insights panel when parameters change.
    """
    settings = get_settings()
    matcher = matcher or Matcher(FingerprintRepository())
    audio = load_audio_bytes(raw, settings.sample_rate)
    fp = fingerprint_samples(audio.samples, settings.sample_rate)
    t0 = time.perf_counter()
    match_output = matcher.match(
        fp.hashes,
        fp.duration_seconds,
        tolerance=tolerance,
        min_confidence=min_confidence,
        min_aligned_hashes=min_aligned_hashes,
        top_k=top_k,
    )
    vote_ms = round((time.perf_counter() - t0) * 1000, 2)

    repo = matcher.repo
    lookup = repo.lookup_hashes([h.value for h in fp.hashes]) if fp.hashes else {}
    grouped: dict[int, list[int]] = {}
    for h in fp.hashes:
        grouped.setdefault(h.value, []).append(h.anchor_frame)
    track_ids: set[int] = set()
    for hits in lookup.values():
        for tid, _off in hits:
            track_ids.add(tid)
    hist_map = _per_track_histograms(lookup, grouped, list(track_ids))
    matches = match_output.matches
    winner = hist_map.get(matches[0].track_id) if matches else None
    histogram = winner[0] if winner else []
    best_delta = winner[3] if winner else None

    return ExplainResponse(
        duration_seconds=round(fp.duration_seconds, 3),
        sample_rate=settings.sample_rate,
        n_fft=settings.n_fft,
        hop_length=settings.hop_length,
        window=settings.window,
        fan_value=settings.fan_value,
        waveform=[],
        spectrogram=[],
        spectrogram_frames=0,
        spectrogram_bins=0,
        peaks=[],
        peak_count=len(fp.peaks),
        hash_examples=[],
        hash_count=len(fp.hashes),
        query_hashes=len(fp.hashes),
        matched_hashes=sum(len(v) for v in lookup.values()),
        db_hits=[],
        tracks_searched=repo.count_tracks(),
        histogram=histogram,
        best_delta_frames=best_delta,
        candidate_tracks=len(track_ids),
        matches=[
            ExplainMatchOut(
                track_id=m.track_id, title=m.title, artist=m.artist,
                confidence=m.confidence, aligned_hashes=m.aligned_hashes,
                offset_seconds=m.offset_seconds,
                histogram=hist_map.get(m.track_id, ([], 0, 0, 0))[0],
                total_hits=hist_map.get(m.track_id, ([], 0, 0, 0))[1],
                spread=hist_map.get(m.track_id, ([], 0, 0, 0))[2],
            )
            for m in matches
        ],
        timings=[ExplainStepTiming(step="rescore_voting", ms=vote_ms)],
        params={
            "tolerance": int(tolerance),
            "min_confidence": float(min_confidence),
            "min_aligned_hashes": int(min_aligned_hashes),
            "top_k": int(top_k),
        },
    )


def explain_file(path: str | Path, matcher: Matcher | None = None) -> ExplainResponse:
    """Educational walkthrough for an audio file on disk."""
    settings = get_settings()
    audio = load_audio(path, settings.sample_rate)
    return explain_bytes(
        _reserialize(audio.samples, settings.sample_rate), matcher,
    )


def _reserialize(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode mono float samples as a 16-bit PCM WAV in memory."""
    import io
    import wave

    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def _unpack(hash_value: int) -> tuple[int, int, int]:
    """Mirror of hashing.unpack_hash (f1, Δt, f2) — kept local to avoid a cycle."""
    f1 = (hash_value >> 36) & ((1 << 20) - 1)
    delta_t = (hash_value >> 20) & ((1 << 16) - 1)
    f2 = hash_value & ((1 << 20) - 1)
    return f1, delta_t, f2


__all__ = ["explain_bytes", "explain_file", "rescore_bytes"]
